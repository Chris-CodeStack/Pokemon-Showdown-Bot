import os
import json
import torch
import torch.nn as nn
from poke_env.player import DoubleBattleOrder, Player
from poke_env.data import GenData

GEN_DATA = GenData.from_gen(9)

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


def best_stab_multiplier(attacker_mon, defender_mon):
    atk_types = get_species_types(attacker_mon)
    def_types = get_species_types(defender_mon)
    if not atk_types or not def_types:
        return 1.0 / 4.0

    best_mult = 0.0
    for atk_t in atk_types:
        chart_row = GEN_DATA.type_chart.get(atk_t, {})
        mult = 1.0
        for def_t in def_types:
            mult *= chart_row.get(def_t, 1.0)
        if mult > best_mult:
            best_mult = mult

    return min(best_mult, 4.0) / 4.0

class VGCBehaviorCloningNet(nn.Module):
    def __init__(self, state_dim, num_actions):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(64, num_actions)

    def forward(self, state):
        features = self.encoder(state)
        return self.action_head(features)


class VGCBehaviorCloningBot(Player):
    def __init__(
        self,
        model_path="vgc_bc_model.pt",
        vocab_path="data/vocab.json",
        calibration_path="data/calibration_config.json",
        temperature=None,
        sample=True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)

        self.move_to_id = vocab["move_to_id"]
        self.mon_to_id = vocab["mon_to_id"]
        self.state_dim = vocab["state_dim"]
        self.num_actions = vocab["num_actions"]
        self.sample = sample

        # Load learned temperature unless explicitly overridden
        if temperature is not None:
            self.temperature = float(temperature)
        elif os.path.exists(calibration_path):
            with open(calibration_path, "r", encoding="utf-8") as f:
                self.temperature = float(json.load(f).get("temperature", 1.0))
        else:
            self.temperature = 1.0

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = VGCBehaviorCloningNet(self.state_dim, self.num_actions).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def _encode_species(self, mon):
        vec = [0.0] * (len(self.mon_to_id) + 1)
        if mon is None:
            vec[-1] = 1.0
            return vec
        idx = self.mon_to_id.get(normalize_key(mon.species), len(self.mon_to_id))
        vec[idx] = 1.0
        return vec        

    def _encode_state(self, battle, slot_idx):
        # Active slots: [my_left, my_right, opp_left, opp_right]
        my_active = list(battle.active_pokemon)
        opp_active = list(battle.opponent_active_pokemon)

        while len(my_active) < 2:
            my_active.append(None)
        while len(opp_active) < 2:
            opp_active.append(None)

        my_hps = [m.current_hp_fraction if (m and not m.fainted) else 0.0 for m in my_active[:2]]
        opp_hps = [m.current_hp_fraction if (m and not m.fainted) else 0.0 for m in opp_active[:2]]

        turn_feat = min(battle.turn / 15.0, 1.0)

        my_alive = sum(1 for m in battle.team.values() if not m.fainted) / 4.0
        opp_fainted = sum(1 for m in battle.opponent_team.values() if m.fainted)
        opp_alive = max(0, 4 - opp_fainted) / 4.0

        actor_is_left = 1.0 if slot_idx == 0 else 0.0

        feat = my_hps + opp_hps + [turn_feat, min(my_alive, 1.0), opp_alive, actor_is_left]
        for mon in my_active[:2] + opp_active[:2]:
            feat.extend(self._encode_species(mon))
        actor_mon = my_active[slot_idx]
        opp_left_mon = opp_active[0]
        opp_right_mon = opp_active[1]
        feat.extend([
            best_stab_multiplier(actor_mon, opp_left_mon),
            best_stab_multiplier(actor_mon, opp_right_mon),
            best_stab_multiplier(opp_left_mon, actor_mon),
            best_stab_multiplier(opp_right_mon, actor_mon),
        ])

        return torch.tensor([feat], dtype=torch.float32, device=self.device)

    def _pick_masked_move(self, battle, slot_idx):
        available_moves = battle.available_moves[slot_idx]
        if not available_moves:
            return None

        state_tensor = self._encode_state(battle, slot_idx)
        with torch.no_grad():
            logits = self.model(state_tensor).squeeze(0) / self.temperature

        # Mask out all moves not currently legal for this slot
        masked_logits = torch.full_like(logits, float("-inf"))
        id_to_legal_move = {}

        for move in available_moves:
            m_key = normalize_key(move.id)
            if m_key in self.move_to_id:
                action_id = self.move_to_id[m_key]
                masked_logits[action_id] = logits[action_id]
                id_to_legal_move[action_id] = move

        # Avoid the single-move / status-only masking trap in Random Doubles
        has_vocab_attack = any(m.base_power > 0 for m in id_to_legal_move.values())
        if len(id_to_legal_move) <= 1 or not has_vocab_attack:
            return max(available_moves, key=lambda m: m.base_power)

        if self.sample:
            probs = torch.softmax(masked_logits, dim=0)
            chosen_action_id = int(torch.multinomial(probs, num_samples=1).item())
        else:
            chosen_action_id = int(torch.argmax(masked_logits).item())

        return id_to_legal_move[chosen_action_id]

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
        move_type = chosen_move.type.name.upper() if chosen_move.type else None
        chart_row = GEN_DATA.type_chart.get(move_type, {}) if move_type else {}

        def target_score(t):
            opp_idx = t - 1  # Showdown foe targets are 1-indexed (1=left, 2=right)
            if opp_idx >= len(opp_active):
                return (-1.0, 0.0)
            target_mon = opp_active[opp_idx]
            if target_mon is None or target_mon.fainted:
                return (-1.0, 0.0)

            mult = 1.0
            if chosen_move.base_power > 0 and chart_row:
                for def_t in get_species_types(target_mon):
                    mult *= chart_row.get(def_t, 1.0)

            # Primary: highest type multiplier; Tie-breaker: lowest remaining HP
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

            chosen_move = self._pick_masked_move(battle, slot_idx)
            mon = battle.active_pokemon[slot_idx]
            if chosen_move is not None and mon is not None:
                target = self._pick_best_target(battle, chosen_move, mon)
                orders[slot_idx] = self.create_order(chosen_move, move_target=target)
        if orders[0] is None or orders[1] is None:
            return self.choose_random_doubles_move(battle)
        return DoubleBattleOrder(orders[0], orders[1])