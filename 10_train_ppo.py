import asyncio
import copy
import os
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
from poke_env.player import DoubleBattleOrder, Player

from bot import (
    VGCBehaviorCloningBot,
    VGCBehaviorCloningNet,
    normalize_key,
)

# --- PPO Hyperparameters ---
BATTLE_FORMAT = "gen9randomdoublesbattle"
BC_MODEL_PATH = "vgc_bc_model.pt"
PPO_MODEL_PATH = "vgc_ppo_model.pt"
VOCAB_PATH = "data/vocab.json"

GREEDY_ITERS = 25          # Iterations against GreedyDoublesBot
SELF_PLAY_ITERS = 10       # Follow-up iterations against self-play snapshot
ITERATIONS = GREEDY_ITERS + SELF_PLAY_ITERS
BATTLES_PER_ITER = 20
PPO_EPOCHS = 4             # Optimization passes per batch
BATCH_SIZE = 64
LR = 1e-4                  # Low LR preserves pretrained BC habits
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
VALUE_COEF = 0.5
ENTROPY_COEF = 0.01
MAX_GRAD_NORM = 0.5


class VGCActorCriticNet(VGCBehaviorCloningNet):
    """Extends your pretrained BC MLP with a critic value head for PPO."""

    def __init__(self, state_dim, num_actions):
        super().__init__(state_dim, num_actions)
        self.value_head = nn.Linear(64, 1)

    def forward_actor_critic(self, state):
        features = self.encoder(state)
        logits = self.action_head(features)
        value = self.value_head(features).squeeze(-1)
        return logits, value

    def export_actor_state_dict(self):
        """Exports only encoder + action_head so vgc_ppo_model.pt drops straight into bot.py."""
        return {
            k: v.cpu()
            for k, v in self.state_dict().items()
            if not k.startswith("value_head.")
        }


def compute_board_score(battle):
    """Shaped intermediate score based on faints and remaining HP fractions."""
    my_fainted = sum(1 for m in battle.team.values() if m.fainted)
    opp_fainted = sum(1 for m in battle.opponent_team.values() if m.fainted)

    my_hp = sum(m.current_hp_fraction for m in battle.team.values() if not m.fainted)
    opp_hp = sum(m.current_hp_fraction for m in battle.opponent_team.values() if not m.fainted)

    return 0.5 * (opp_fainted - my_fainted) + 0.15 * (my_hp - opp_hp)


class PPOLearnerBot(VGCBehaviorCloningBot):
    """Plays live battles while recording masked policy transitions for PPO."""

    def __init__(self, ac_model, vocab_path=VOCAB_PATH, **kwargs):
        super().__init__(
            model_path=BC_MODEL_PATH,
            vocab_path=vocab_path,
            temperature=1.0,
            sample=True,
            **kwargs,
        )
        self.ac_model = ac_model
        self.model = ac_model
        self.trajectories = {}   # battle_tag -> list of transition dicts
        self.prev_scores = {}    # battle_tag -> last board score

    def clear_rollout_buffer(self):
        self.trajectories.clear()
        self.prev_scores.clear()

    def _pick_masked_move(self, battle, slot_idx):
        available_moves = battle.available_moves[slot_idx]
        if not available_moves:
            return None

        state_tensor = self._encode_state(battle, slot_idx)

        # Build boolean legal-action mask over the 50-move vocabulary
        mask = torch.zeros(self.num_actions, dtype=torch.bool, device=self.device)
        id_to_legal_move = {}
        for move in available_moves:
            m_key = normalize_key(move.id)
            if m_key in self.move_to_id:
                action_id = self.move_to_id[m_key]
                mask[action_id] = True
                id_to_legal_move[action_id] = move

        if not id_to_legal_move:
            return available_moves[0]

        # Run in eval mode so BatchNorm1d uses running stats on batch size 1
        self.ac_model.eval()
        with torch.no_grad():
            logits, value = self.ac_model.forward_actor_critic(state_tensor)
            logits = logits.squeeze(0)
            value = value.squeeze(0)

            masked_logits = logits.masked_fill(~mask, float("-inf"))
            dist = Categorical(logits=masked_logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        # Record shaped step reward from board delta since previous decision
        tag = battle.battle_tag
        cur_score = compute_board_score(battle)
        if tag in self.trajectories and len(self.trajectories[tag]) > 0:
            step_reward = cur_score - self.prev_scores[tag]
            self.trajectories[tag][-1]["reward"] += step_reward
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

        return id_to_legal_move[int(action.item())]

    def finalize_trajectories(self):
        """Attaches terminal win/loss rewards (+2.0 / -2.0) to finished battles."""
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
    """Computes Generalized Advantage Estimation (GAE) returns and advantages."""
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
    """Runs clipped PPO mini-batch updates with legal-action masking."""
    n_samples = batch_data["states"].shape[0]
    if n_samples < 2:
        return 0.0, 0.0

    ac_model.train()
    total_policy_loss = 0.0
    total_value_loss = 0.0
    update_steps = 0

    for _ in range(PPO_EPOCHS):
        perm = torch.randperm(n_samples)
        for start in range(0, n_samples, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            # BatchNorm1d requires at least 2 samples in train() mode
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

            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = nn.functional.mse_loss(values, ret)
            loss = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(ac_model.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            total_policy_loss += float(policy_loss.item())
            total_value_loss += float(value_loss.item())
            update_steps += 1

    if update_steps == 0:
        return 0.0, 0.0
    return total_policy_loss / update_steps, total_value_loss / update_steps

class GreedyDoublesBot(Player):
    """Heuristic opponent: picks the highest base-power legal move per slot."""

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

async def train_ppo_self_play():
    if not os.path.exists(BC_MODEL_PATH):
        print(f"Error: '{BC_MODEL_PATH}' not found. Run '3_train_bc_model.py' first.")
        return

    import json
    with open(VOCAB_PATH, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ac_model = VGCActorCriticNet(vocab["state_dim"], vocab["num_actions"]).to(device)

    bc_weights = torch.load(BC_MODEL_PATH, map_location=device)
    ac_model.load_state_dict(bc_weights, strict=False)
    optimizer = torch.optim.Adam(ac_model.parameters(), lr=LR)

    learner = PPOLearnerBot(
        ac_model=ac_model,
        battle_format=BATTLE_FORMAT,
        max_concurrent_battles=5,
    )
    greedy_opponent = GreedyDoublesBot(
        battle_format=BATTLE_FORMAT,
        max_concurrent_battles=5,
    )
    self_opponent = VGCBehaviorCloningBot(
        model_path=BC_MODEL_PATH,
        vocab_path=VOCAB_PATH,
        temperature=1.0,
        sample=True,
        battle_format=BATTLE_FORMAT,
        max_concurrent_battles=5,
    )

    print("=" * 75)
    print("PPO FINE-TUNING (CURRICULUM: GREEDY -> SELF-PLAY)")
    print("=" * 75)
    print(f"Device: {device} | State Dim: {vocab['state_dim']} | Battles/Iter: {BATTLES_PER_ITER}\n")
    print(f"{'Iter':<5} | {'Opponent':<9} | {'Win Rate':<10} | {'Steps':<7} | {'Policy Loss':<12} | {'Value Loss':<10} | {'Snapshot'}")
    print("-" * 78)

    try:
        for it in range(1, ITERATIONS + 1):
            is_greedy_phase = it <= GREEDY_ITERS
            active_opp = greedy_opponent if is_greedy_phase else self_opponent
            opp_label = "Greedy" if is_greedy_phase else "SelfPlay"

            # Sync self-play opponent right when entering phase 2
            if it == GREEDY_ITERS + 1:
                self_opponent.model.load_state_dict(copy.deepcopy(ac_model.export_actor_state_dict()))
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
            if not is_greedy_phase and win_rate >= 55.0:
                self_opponent.model.load_state_dict(copy.deepcopy(ac_model.export_actor_state_dict()))
                self_opponent.model.to(device)
                self_opponent.model.eval()
                snapshot_msg = "Updated"

            print(
                f"{it:<5} | {opp_label:<9} | {win_rate:>6.1f}%   | {n_steps:<7} | "
                f"{p_loss:<12.4f} | {v_loss:<10.4f} | {snapshot_msg}"
            )

            torch.save(ac_model.export_actor_state_dict(), PPO_MODEL_PATH)

    finally:
        await learner.ps_client.stop_listening()
        await greedy_opponent.ps_client.stop_listening()
        await self_opponent.ps_client.stop_listening()

    print(f"\nDone! Fine-tuned PPO actor weights saved to '{PPO_MODEL_PATH}'.")


if __name__ == "__main__":
    asyncio.run(train_ppo_self_play())