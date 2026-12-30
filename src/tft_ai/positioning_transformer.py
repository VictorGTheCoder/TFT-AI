"""Entity-attention positioning actor/critic, with optional public role/range."""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn

from .minimal_policy import _board
from .positioning_ppo import PositioningActorCritic, MODEL_SCHEMA as MLP_SCHEMA

SCHEMA = "tft.positioning-entity.v1"
ROLES = ("Tank", "Fighter", "Assassin", "Marksman", "Caster", "Specialist")
VARIANTS = ("mlp", "mlp-semantic", "transformer", "transformer-semantic")


def catalog_semantics(champions):
    """Use the installed, verified native data, not scenario overrides."""
    from .runtime import verify_installed, package_root
    from .corpus import MANIFEST_PATH, _champion_catalog, _resource
    import json
    verify_installed()
    root = package_root()
    raw, _ = _resource(root, MANIFEST_PATH)
    catalog, _, _ = _champion_catalog(root, json.loads(raw))
    return {name: [catalog[name]["combatRole"], catalog[name]["stats"]["range"]]
            for name in champions}


def _validate_semantics(champions, semantics):
    if semantics is None:
        return None
    if set(champions) != set(semantics):
        raise ValueError("semantic vocabulary must exactly match champion vocabulary")
    result = {}
    for name, (role, attack_range) in semantics.items():
        if role not in ROLES or isinstance(attack_range, bool) or not isinstance(attack_range, (int, float)) or not math.isfinite(attack_range) or not 0 < attack_range <= 7:
            raise ValueError("invalid public role/range for " + name)
        result[name] = [role, float(attack_range)]
    return result


def _semantic_vector(name, semantics):
    if semantics is None:
        return []
    role, attack_range = semantics.get(name, (None, 0))
    return [float(role == r) for r in ROLES] + [attack_range / 7]


class SemanticMLP(PositioningActorCritic):
    """Same baseline topology, adding seven public semantic input features."""
    variant = "mlp-semantic"

    def __init__(self, champions, items, semantics, width=64):
        super().__init__(champions, items, width)
        self.semantics = _validate_semantics(champions, semantics)
        if self.semantics is None:
            raise ValueError("semantic model requires role/range data")
        self.unit = nn.Sequential(nn.Linear(36, width), nn.ReLU(),
                                  nn.Linear(width, width), nn.ReLU())

    def _unit(self, unit, own):
        device = self.champion.weight.device
        champion = self.champion(torch.tensor(self.champion_index.get(unit["championId"], 0), device=device))
        ids = [self.item_index.get(name, 0) for name in unit["itemIds"]]
        items = self.item(torch.tensor(ids, dtype=torch.long, device=device)).sum(0) if ids else champion.new_zeros(8)
        features = champion.new_tensor([unit["star"]/3, unit["x"]/6, unit["y"]/7, float(own), len(ids)/3]
                                       + _semantic_vector(unit["championId"], self.semantics))
        return self.unit(torch.cat((champion, items, features)))

    def save(self, path, metadata=None):
        _save(self, path, metadata)


class EntityTransformer(PositioningActorCritic):
    """Full entity attention and candidate-to-board attention; no pooling of raw units.

    A summary token carries the move budget. Entity order has no positional
    encoding; coordinates are features. All candidates are native legal actions.
    Padding is masked, and dropout is zero for consistent PPO probabilities.
    """
    def __init__(self, champions, items, semantics=None, width=128, layers=4, heads=4, ff=512):
        nn.Module.__init__(self)
        if width < 8 or width % heads or layers < 1 or ff < width:
            raise ValueError("invalid transformer dimensions")
        if len(set(champions)) != len(champions) or len(set(items)) != len(items):
            raise ValueError("duplicate vocabulary")
        self.champions, self.items = list(champions), list(items)
        self.champion_index = {name: i+1 for i, name in enumerate(champions)}
        self.item_index = {name: i+1 for i, name in enumerate(items)}
        self.semantics = _validate_semantics(champions, semantics)
        self.variant = "transformer-semantic" if semantics is not None else "transformer"
        self.width, self.layers, self.heads, self.ff = width, layers, heads, ff
        self.champion = nn.Embedding(len(champions)+1, 16)
        self.item = nn.Embedding(len(items)+1, 8)
        self.input = nn.Linear(29 + (7 if semantics is not None else 0), width)
        self.summary = nn.Parameter(torch.zeros(width))
        self.budget = nn.Linear(1, width)
        layer = nn.TransformerEncoderLayer(width, heads, ff, dropout=0.,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(width),
                                             enable_nested_tensor=False)
        self.query = nn.Sequential(nn.Linear(3*width+3, width), nn.GELU(), nn.LayerNorm(width))
        self.candidate_attention = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True)
        self.move = nn.Sequential(nn.Linear(2*width, width), nn.GELU(), nn.Linear(width, 1))
        self.pass_head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        self.value_head = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def _encode_row(self, obs, mask, remaining, maximum):
        if type(maximum) is not int or maximum < 1 or type(remaining) is not int or not 0 <= remaining <= maximum:
            raise ValueError("invalid move budget")
        own, enemy = _board(obs)
        pos = obs["positioning"]
        if pos["schemaId"] != "tft.observation.positioning.v1" or pos["playerId"] != obs["observerPlayerId"] or mask["schemaVersion"] != 2:
            raise ValueError("unsupported positioning contract")
        by_xy = {(u["x"], u["y"]): (i+1, u["championId"]) for i,u in enumerate(own)}
        if len(by_xy) != len(own):
            raise ValueError("duplicate own coordinates")
        refs, locations = {}, {}
        for ref in pos["units"]:
            key = (ref["x"], ref["y"])
            cell = (ref["col"], ref["row"])
            uid = ref["unitId"]
            if key not in by_xy or by_xy[key][1] != ref["championId"] or uid in refs or cell in locations:
                raise ValueError("invalid positioning reference")
            refs[uid], locations[cell] = by_xy[key][0], by_xy[key][0]
        if len(refs) != len(own) or len(set(refs.values())) != len(own):
            raise ValueError("incomplete positioning references")
        actions = sorted(tuple(e["action"]) for e in mask["entries"] if e["legal"] is True)
        if not actions or len(actions) != len(set(actions)):
            raise ValueError("invalid legal action list")
        sources, occupants, destinations, passes = [], [], [], []
        for a in actions:
            is_pass = a == (0,)
            if not is_pass and (len(a) != 6 or a[0] != 5 or a[2:4] != (1,0) or a[1] not in refs or not 0 <= a[4] < 7 or not 0 <= a[5] < 4):
                raise ValueError("invalid native candidate")
            src = 0 if is_pass else refs[a[1]]
            occ = 0 if is_pass else locations.get(a[4:6], 0)
            sources.append(src)
            occupants.append(occ)
            destinations.append([0.,0.,0.] if is_pass else [a[4]/6,a[5]/3,float(occ != 0)])
            passes.append(is_pass)
        units = [(u, True) for u in own] + [(u, False) for u in enemy]
        return units, [list(a) for a in actions], sources, occupants, destinations, passes, remaining/maximum

    def forward_batch(self, rows):
        """One padded tensor batch of variable board and legal-candidate counts."""
        if not rows:
            raise ValueError("empty batch")
        data = [self._encode_row(r["observation"], r["legal_action_mask"],
                                r["remaining_moves"], r["max_moves"]) for r in rows]
        b, n, a = len(data), max(len(d[0]) for d in data), max(len(d[1]) for d in data)
        k = max(1, max((len(u["itemIds"]) for d in data for u,_ in d[0]), default=0))
        features = 5 + (7 if self.semantics is not None else 0)
        # Assemble on CPU, transfer once per tensor to the model device.
        ids = torch.zeros((b,n), dtype=torch.long)
        item_ids = torch.zeros((b,n,k), dtype=torch.long)
        item_mask = torch.zeros((b,n,k), dtype=torch.bool)
        f = torch.zeros((b,n,features))
        padding = torch.ones((b,n+1), dtype=torch.bool)
        padding[:,0] = False
        source = torch.zeros((b,a), dtype=torch.long)
        occupant = torch.zeros_like(source)
        dest = torch.zeros((b,a,3))
        passes = torch.zeros((b,a), dtype=torch.bool)
        budgets = torch.tensor([[d[-1]] for d in data])
        for i,(units, actions, src, occ, dst, ps, _) in enumerate(data):
            for j,(u,own) in enumerate(units):
                ids[i,j] = self.champion_index.get(u["championId"],0)
                it = [self.item_index.get(x,0) for x in u["itemIds"]]
                if it:
                    item_ids[i,j,:len(it)] = torch.tensor(it)
                    item_mask[i,j,:len(it)] = True
                f[i,j] = torch.tensor([u["star"]/3,u["x"]/6,u["y"]/7,float(own),len(it)/3]
                                      + _semantic_vector(u["championId"],self.semantics))
                padding[i,j+1] = False
            m = len(actions)
            source[i,:m], occupant[i,:m] = torch.tensor(src), torch.tensor(occ)
            dest[i,:m], passes[i,:m] = torch.tensor(dst), torch.tensor(ps)
        device = self.champion.weight.device
        ids,item_ids,item_mask,f,padding,source,occupant,dest,passes,budgets = [
            x.to(device) for x in (ids,item_ids,item_mask,f,padding,source,occupant,dest,passes,budgets)]
        unit_tokens = self.input(torch.cat((self.champion(ids),
                                 (self.item(item_ids)*item_mask.unsqueeze(-1)).sum(2),f),-1))
        summary = self.summary.unsqueeze(0) + self.budget(budgets)
        tokens = self.encoder(torch.cat((summary.unsqueeze(1),unit_tokens),1),
                              src_key_padding_mask=padding)
        context = tokens[:,0]
        batch = torch.arange(b,device=device).unsqueeze(1)
        source_tokens = tokens[batch,source]
        occupant_tokens = tokens[batch,occupant] * (occupant != 0).unsqueeze(-1)
        q = self.query(torch.cat((context.unsqueeze(1).expand(-1,a,-1),
                                  source_tokens,occupant_tokens,dest),-1))
        attended,_ = self.candidate_attention(q,tokens,tokens,key_padding_mask=padding,need_weights=False)
        scores = self.move(torch.cat((q,attended),-1)).squeeze(-1)
        scores = torch.where(passes,self.pass_head(context),scores)
        values = self.value_head(context).squeeze(-1)
        return [(d[1],scores[i,:len(d[1])],values[i]) for i,d in enumerate(data)]

    def forward(self, observation, legal_actions, remaining_moves, max_moves):
        return self.forward_batch([dict(observation=observation, legal_action_mask=legal_actions,
                                        remaining_moves=remaining_moves,max_moves=max_moves)])[0]

    def save(self, path, metadata=None):
        _save(self,path,metadata)


def _save(model,path,metadata):
    config = {"width":model.width}
    if isinstance(model,EntityTransformer):
        config.update(layers=model.layers,heads=model.heads,ff=model.ff)
    torch.save({"schema":SCHEMA,"variant":model.variant,"champions":model.champions,"items":model.items,
                "semantics":model.semantics,"config":config,"weights":model.state_dict(),
                "metadata":metadata or {}},path)


def make_model(variant,champions,items,semantics=None,**config):
    if variant not in VARIANTS:
        raise ValueError("unknown positioning model variant")
    if variant.endswith("-semantic") != (semantics is not None):
        raise ValueError("feature configuration does not match architecture variant")
    if variant == "mlp":
        return PositioningActorCritic(champions,items,**config)
    if variant == "mlp-semantic":
        return SemanticMLP(champions,items,semantics,**config)
    return EntityTransformer(champions,items,semantics,**config)


def load_model(path,device="cpu"):
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    if checkpoint["schema"] == MLP_SCHEMA:
        model = PositioningActorCritic(checkpoint["champions"],checkpoint["items"],checkpoint["width"])
    elif checkpoint["schema"] == SCHEMA:
        model = make_model(checkpoint["variant"],checkpoint["champions"],checkpoint["items"],
                           checkpoint["semantics"],**checkpoint["config"])
    else:
        raise ValueError("unsupported positioning checkpoint schema")
    model.load_state_dict(checkpoint["weights"])
    return model.to(device).eval()
