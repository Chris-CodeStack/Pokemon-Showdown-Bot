import torch
import torch.nn as nn
from poke_env.data import GenData
from poke_env.player import DoubleBattleOrder, Player

GEN_DATA = GenData.from_gen(9)
STATE_DIM = 8 + (4 * 6)  # 8 board features + 4 move slots * 6 features = 32
NUM_ACTIONS = 4


def normalize_key(name):
    return "".join(ch.lower() for ch in name if ch.isalnum())


def get_species_types(mon):
    if mon is None:
        return []
    key = normalize_key(mon.species)
    entry = GEN_DATA.pokedex.get(key)
    if not entry:
        return []
    return [t.upper() for t in entry.get("types", [])]


def move_type_multiplier(move, defender_mon):
    if defender_mon is None or defender_mon.fainted or move.type is None:
        return 1.0
    move_type = move.type.name.upper()
    chart_row = GEN_DATA.type_chart.get(move_type, {})
    mult = 1.0
    for def_t in get_species_types(defender_mon):
        mult *= chart_row.get(def_t, 1.0)
    return mult


class SlotActorCriticNet(nn.Module):
    """Actor-Critic MLP mapping 32 board+move features to 4 move-slot logits + value."""

    def __init__(self, state_dim=STATE_DIM, num_actions=NUM_ACTIONS):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(64, num_actions)
        self.value_head = nn.Linear(64, 1)

    def forward_actor_critic(self, state):
        features = self.encoder(state)
        logits = self.action_head(features)
        value = self.value_head(features).squeeze(-1)
        return logits, value

    def forward(self, state):
        logits, _ = self.forward_actor_critic(state)
        return logits


class SlotPPOBot(Player):
    """4-slot move-feature PPO agent with type-aware target selection."""

    def __init__(self, model_path="vgc_slot_ppo_model.pt", sample=False, **kwargs):
        super().__init__(**kwargs)
        self.sample = sample
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SlotActorCriticNet().to(self.device)

        if model_path is not None:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def _encode_state(self, battle, slot_idx, available_moves):
        my_active = list(battle.active_pokemon)
        opp_active = list(battle.opponent_active_pokemon)
        while len(my_active) < 2:
            my_active.append(None)
        while len(opp_active) < 2:
            opp_active.append(None)

        my_hps = [m.current_hp_fraction if (m and not m.fainted) else 0.0 for m in my_active[:2]]
        opp_hps = [m.current_hp_fraction if (m and not m.fainted) else 0.0 for m in opp_active[:2]]
        turn_feat = min(battle.turn / 15.0, 1.0)

        my_alive = sum(1 for m in battle.team.values() if not m.fainted) / 6.0
        opp_fainted = sum(1 for m in battle.opponent_team.values() if m.fainted)
        opp_alive = max(0, 6 - opp_fainted) / 6.0
        actor_is_left = 1.0 if slot_idx == 0 else 0.0

        feat = my_hps + opp_hps + [turn_feat, min(my_alive, 1.0), opp_alive, actor_is_left]

        actor_mon = my_active[slot_idx]
        actor_types = set(get_species_types(actor_mon))
        live_foes = [m for m in opp_active[:2] if m is not None and not m.fainted]

        # Encode up to 4 move slots (6 features each)
        for i in range(NUM_ACTIONS):
            if i < len(available_moves):
                move = available_moves[i]
                bp = float(move.base_power)
                is_status = 1.0 if bp == 0.0 else 0.0
                move_type = move.type.name.upper() if move.type else ""
                is_stab = 1.0 if (move_type in actor_types and bp > 0.0) else 0.0

                if bp > 0.0 and live_foes:
                    best_mult = max(move_type_multiplier(move, foe) for foe in live_foes)
                else:
                    best_mult = 1.0 if bp > 0.0 else 0.0

                eff_power = bp * (1.5 if is_stab > 0.0 else 1.0) * best_mult
                acc = float(move.accuracy) if move.accuracy is not None else 1.0

                feat.extend([
                    min(bp / 150.0, 1.5),
                    is_stab,
                    min(best_mult, 4.0) / 4.0,
                    min(eff_power / 300.0, 2.0),
                    is_status,
                    min(max(acc, 0.0), 1.0),
                ])
            else:
                feat.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

        return torch.tensor([feat], dtype=torch.float32, device=self.device)

    def _pick_slot_move(self, battle, slot_idx):
        available_moves = battle.available_moves[slot_idx][:NUM_ACTIONS]
        if not available_moves:
            return None

        state_tensor = self._encode_state(battle, slot_idx, available_moves)
        mask = torch.zeros(NUM_ACTIONS, dtype=torch.bool, device=self.device)
        mask[: len(available_moves)] = True

        with torch.no_grad():
            logits = self.model(state_tensor).squeeze(0)
            masked_logits = logits.masked_fill(~mask, float("-inf"))

            if self.sample:
                probs = torch.softmax(masked_logits, dim=0)
                action_idx = int(torch.multinomial(probs, num_samples=1).item())
            else:
                action_idx = int(torch.argmax(masked_logits).item())

        return available_moves[action_idx]

    def _pick_best_target(self, battle, chosen_move, mon):
        targets = battle.get_possible_showdown_targets(chosen_move, mon)
        if not targets:
            return 0

        foe_targets = [t for t in targets if t > 0]
        if not foe_targets:
            return targets[0]
        if len(foe_targets) == 1:
            return foe_targets[0]

        opp_active = list(battle.opponent_active_pokemon)

        def target_score(t):
            opp_idx = t - 1
            if opp_idx >= len(opp_active):
                return (-1.0, 0.0)
            target_mon = opp_active[opp_idx]
            if target_mon is None or target_mon.fainted:
                return (-1.0, 0.0)

            mult = move_type_multiplier(chosen_move, target_mon) if chosen_move.base_power > 0 else 1.0
            return (mult, -target_mon.current_hp_fraction)

        return max(foe_targets, key=target_score)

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

            chosen_move = self._pick_slot_move(battle, slot_idx)
            mon = battle.active_pokemon[slot_idx]
            if chosen_move is not None and mon is not None:
                target = self._pick_best_target(battle, chosen_move, mon)
                orders[slot_idx] = self.create_order(chosen_move, move_target=target)

        if orders[0] is None or orders[1] is None:
            return self.choose_random_doubles_move(battle)
        return DoubleBattleOrder(orders[0], orders[1])