import asyncio
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from poke_env.player import DoubleBattleOrder, Player

from slot_ppo_bot import NUM_ACTIONS, SlotActorCriticNet, SlotPPOBot

# --- PPO Hyperparameters ---
BATTLE_FORMAT = "gen9randomdoublesbattle"
MODEL_SAVE_PATH = "vgc_slot_ppo_model.pt"

GREEDY_ITERS = 30
SELF_PLAY_ITERS = 15
ITERATIONS = GREEDY_ITERS + SELF_PLAY_ITERS
BATTLES_PER_ITER = 20
PPO_EPOCHS = 4
BATCH_SIZE = 64
LR = 3e-4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.02
MAX_GRAD_NORM = 0.5


def compute_board_score(battle):
    my_fainted = sum(1 for m in battle.team.values() if m.fainted)
    opp_fainted = sum(1 for m in battle.opponent_team.values() if m.fainted)
    my_hp = sum(m.current_hp_fraction for m in battle.team.values() if not m.fainted)
    opp_hp = sum(m.current_hp_fraction for m in battle.opponent_team.values() if not m.fainted)
    return 0.5 * (opp_fainted - my_fainted) + 0.15 * (my_hp - opp_hp)


class GreedyDoublesBot(Player):
    def choose_move(self, battle):
        orders = [None, None]
        used_switches = set()

        for slot_idx in range(2):
            if battle.force_switch[slot_idx]:
                switches = [
                    mon for mon in battle.available_switches[slot_idx]
                    if mon not in used_switches
                ]
                if switches:
                    used_switches.add(switches[0])
                    orders[slot_idx] = self.create_order(switches[0])
                continue

            available_moves = battle.available_moves[slot_idx]
            mon = battle.active_pokemon[slot_idx]
            if available_moves and mon is not None:
                best_move = max(available_moves, key=lambda m: m.base_power)
                targets = battle.get_possible_showdown_targets(best_move, mon)
                foe_targets = [t for t in targets if t > 0]
                target = foe_targets[0] if foe_targets else (targets[0] if targets else 0)
                orders[slot_idx] = self.create_order(best_move, move_target=target)

        if orders[0] is None or orders[1] is None:
            return self.choose_random_doubles_move(battle)
        return DoubleBattleOrder(orders[0], orders[1])


class SlotPPOLearnerBot(SlotPPOBot):
    def __init__(self, ac_model, **kwargs):
        super().__init__(model_path=None, sample=True, **kwargs)
        self.model = ac_model
        self.trajectories = {}
        self.prev_scores = {}

    def clear_rollout_buffer(self):
        self.trajectories.clear()
        self.prev_scores.clear()

    def _pick_slot_move(self, battle, slot_idx):
        available_moves = battle.available_moves[slot_idx][:NUM_ACTIONS]
        if not available_moves:
            return None

        state_tensor = self._encode_state(battle, slot_idx, available_moves)
        mask = torch.zeros(NUM_ACTIONS, dtype=torch.bool, device=self.device)
        mask[: len(available_moves)] = True

        self.model.eval()
        with torch.no_grad():
            logits, value = self.model.forward_actor_critic(state_tensor)
            logits = logits.squeeze(0)
            value = value.squeeze(0)

            masked_logits = logits.masked_fill(~mask, float("-inf"))
            dist = Categorical(logits=masked_logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        tag = battle.battle_tag
        cur_score = compute_board_score(battle)
        if tag in self.trajectories and len(self.trajectories[tag]) > 0:
            self.trajectories[tag][-1]["reward"] += cur_score - self.prev_scores[tag]
        else:
            self.trajectories[tag] = []
        self.prev_scores[tag] = cur_score

        self.trajectories[tag].append({
            "state": state_tensor.squeeze(0).cpu(),
            "mask": mask.cpu(),
            "action": int(action.item()),
            "log_prob": float(log_prob.item()),
            "value": float(value.item()),
            "reward": 0.0,
        })

        return available_moves[int(action.item())]

    def finalize_trajectories(self):
        completed = []
        for tag, traj in self.trajectories.items():
            battle = self.battles.get(tag)
            if battle is None or not battle.finished or len(traj) == 0:
                continue
            if battle.won is True:
                traj[-1]["reward"] += 2.0
            elif battle.won is False:
                traj[-1]["reward"] -= 2.0
            completed.append(traj)
        return completed


def compute_gae_dataset(trajectories, gamma=GAMMA, gae_lambda=GAE_LAMBDA):
    states, masks, actions, old_log_probs, returns, advantages = [], [], [], [], [], []
    for traj in trajectories:
        T = len(traj)
        adv = np.zeros(T, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(T)):
            next_val = 0.0 if t == T - 1 else traj[t + 1]["value"]
            delta = traj[t]["reward"] + gamma * next_val - traj[t]["value"]
            last_gae = delta + gamma * gae_lambda * last_gae
            adv[t] = last_gae

        for t in range(T):
            states.append(traj[t]["state"])
            masks.append(traj[t]["mask"])
            actions.append(traj[t]["action"])
            old_log_probs.append(traj[t]["log_prob"])
            advantages.append(adv[t])
            returns.append(adv[t] + traj[t]["value"])

    if not states:
        return None

    adv_tensor = torch.tensor(advantages, dtype=torch.float32)
    if adv_tensor.numel() > 1:
        adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_tensor.std() + 1e-8)

    return {
        "states": torch.stack(states),
        "masks": torch.stack(masks),
        "actions": torch.tensor(actions, dtype=torch.long),
        "old_log_probs": torch.tensor(old_log_probs, dtype=torch.float32),
        "returns": torch.tensor(returns, dtype=torch.float32),
        "advantages": adv_tensor,
    }


def ppo_update(ac_model, optimizer, batch_data, device):
    n_samples = batch_data["states"].shape[0]
    if n_samples < 2:
        return 0.0, 0.0

    ac_model.train()
    total_p, total_v, steps = 0.0, 0.0, 0

    for _ in range(PPO_EPOCHS):
        perm = torch.randperm(n_samples)
        for start in range(0, n_samples, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            if len(idx) < 2:
                continue

            s = batch_data["states"][idx].to(device)
            m = batch_data["masks"][idx].to(device)
            a = batch_data["actions"][idx].to(device)
            old_lp = batch_data["old_log_probs"][idx].to(device)
            ret = batch_data["returns"][idx].to(device)
            adv = batch_data["advantages"][idx].to(device)

            logits, values = ac_model.forward_actor_critic(s)
            masked_logits = logits.masked_fill(~m, float("-inf"))
            dist = Categorical(logits=masked_logits)

            new_lp = dist.log_prob(a)
            entropy = dist.entropy().mean()

            ratios = torch.exp(new_lp - old_lp)
            surr1 = ratios * adv
            surr2 = torch.clamp(ratios, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv

            p_loss = -torch.min(surr1, surr2).mean()
            v_loss = nn.functional.mse_loss(values, ret)
            loss = p_loss + VALUE_COEF * v_loss - ENTROPY_COEF * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ac_model.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            total_p += float(p_loss.item())
            total_v += float(v_loss.item())
            steps += 1

    return (total_p / steps, total_v / steps) if steps > 0 else (0.0, 0.0)


async def train_slot_ppo():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ac_model = SlotActorCriticNet().to(device)
    optimizer = torch.optim.Adam(ac_model.parameters(), lr=LR)

    learner = SlotPPOLearnerBot(
        ac_model=ac_model,
        battle_format=BATTLE_FORMAT,
        max_concurrent_battles=5,
    )
    greedy_opponent = GreedyDoublesBot(
        battle_format=BATTLE_FORMAT,
        max_concurrent_battles=5,
    )
    self_opponent = SlotPPOBot(
        model_path=None,
        sample=True,
        battle_format=BATTLE_FORMAT,
        max_concurrent_battles=5,
    )

    print("=" * 75)
    print("4-SLOT MOVE-FEATURE PPO TRAINING (CURRICULUM: GREEDY -> SELF-PLAY)")
    print("=" * 75)
    print(f"Device: {device} | State Dim: 32 | Actions: 4 Slots | Battles/Iter: {BATTLES_PER_ITER}\n")
    print(f"{'Iter':<5} | {'Opponent':<9} | {'Win Rate':<10} | {'Steps':<7} | {'Policy Loss':<12} | {'Value Loss':<10} | {'Snapshot'}")
    print("-" * 78)

    try:
        for it in range(1, ITERATIONS + 1):
            is_greedy = it <= GREEDY_ITERS
            active_opp = greedy_opponent if is_greedy else self_opponent
            opp_label = "Greedy" if is_greedy else "SelfPlay"

            if it == GREEDY_ITERS + 1:
                self_opponent.model.load_state_dict(copy.deepcopy(ac_model.state_dict()))
                self_opponent.model.to(device)
                self_opponent.model.eval()

            learner.reset_battles()
            active_opp.reset_battles()
            learner.clear_rollout_buffer()

            await learner.battle_against(active_opp, n_battles=BATTLES_PER_ITER)

            win_rate = (learner.n_won_battles / max(1, learner.n_finished_battles)) * 100.0
            trajectories = learner.finalize_trajectories()
            batch_data = compute_gae_dataset(trajectories)

            if batch_data is None:
                print(f"{it:<5} | {opp_label:<9} | {win_rate:>6.1f}%   | 0       | skipped")
                continue

            p_loss, v_loss = ppo_update(ac_model, optimizer, batch_data, device)
            n_steps = batch_data["states"].shape[0]

            snapshot_msg = "-"
            if not is_greedy and win_rate >= 55.0:
                self_opponent.model.load_state_dict(copy.deepcopy(ac_model.state_dict()))
                self_opponent.model.to(device)
                self_opponent.model.eval()
                snapshot_msg = "Updated"

            print(
                f"{it:<5} | {opp_label:<9} | {win_rate:>6.1f}%   | {n_steps:<7} | "
                f"{p_loss:<12.4f} | {v_loss:<10.4f} | {snapshot_msg}"
            )

            torch.save(ac_model.state_dict(), MODEL_SAVE_PATH)

    finally:
        await learner.ps_client.stop_listening()
        await greedy_opponent.ps_client.stop_listening()
        await self_opponent.ps_client.stop_listening()

    print(f"\nDone! Saved 4-slot PPO weights to '{MODEL_SAVE_PATH}'.")


if __name__ == "__main__":
    asyncio.run(train_slot_ppo())