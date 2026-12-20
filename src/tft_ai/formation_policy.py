"""Batched constructive positioning: sample one full legal formation at a time."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Categorical

from .minimal_policy import _board
from .positioning_task import roster
from .positioning_transformer import _validate_semantics, _semantic_vector

SCHEMA = "tft.constructive-formation.v1"


def encode_formation(observation, mask):
    """Public data only; native transport IDs resolve legal destinations."""
    own, enemy = _board(observation)
    pos = observation["positioning"]
    if (pos["schemaId"] != "tft.observation.positioning.v1"
            or pos["playerId"] != observation["observerPlayerId"]
            or mask["schemaVersion"] != 2):
        raise ValueError("unsupported formation input contract")
    refs = roster(observation)
    if not refs or len(refs) != len(own):
        raise ValueError("incomplete native roster")
    actions = {tuple(e["action"]) for e in mask["entries"] if e["legal"] is True}
    if (0,) not in actions:
        raise ValueError("native pass is not legal")
    cells = []
    for ref in refs:
        destinations = {(ref["col"], ref["row"])}
        destinations.update(a[4:] for a in actions
                            if len(a) == 6 and a[:4] == (5, ref["unitId"], 1, 0))
        cells.append(destinations)
    common = sorted(set.intersection(*cells))
    if len(common) < len(refs) or any(not (0 <= x < 7 and 0 <= y < 4) for x,y in common):
        raise ValueError("insufficient common native legal cells")
    # The own starting formation is intentionally not a model input.
    units = [{"championId":r["signature"][0], "star":r["signature"][1],
              "itemIds":r["signature"][2], "x":0, "y":0, "own":True} for r in refs]
    units.extend(dict({k:u[k] for k in ("championId","star","itemIds","x","y")}, own=False) for u in sorted(enemy, key=lambda u:(
        u["championId"], u["star"], sorted(u["itemIds"]), u["x"], u["y"])))
    return {"units":units, "own_count":len(refs), "cells":[list(c) for c in common],
            "signatures":[r["signature"] for r in refs]}


def decode_layout(encoded, choices):
    if len(choices) != encoded["own_count"] or len(set(choices)) != len(choices):
        raise ValueError("formation must assign each owned unit to a distinct cell")
    if any(type(c) is not int or not 0 <= c < len(encoded["cells"]) for c in choices):
        raise ValueError("formation choice is outside native candidate cells")
    return [{"signature":sig, "col":encoded["cells"][c][0], "row":encoded["cells"][c][1]}
            for sig,c in zip(encoded["signatures"], choices)]


class FormationPolicy(nn.Module):
    """Entity encoder and autoregressive pointer decoder with no teacher.

    A recurrent summary retains previous assignments; attention gives every
    unit a representation conditioned on the complete public matchup.
    All K candidates for all B matchups are decoded together. The value
    estimates a single complete-formation reward for the PPO comparison.
    """
    def __init__(self, champions, items, semantics, width=128, layers=4, heads=4, ff=512):
        super().__init__()
        if width < 8 or heads < 1 or width % heads or layers < 1 or ff < width:
            raise ValueError("invalid formation dimensions")
        if len(set(champions)) != len(champions) or len(set(items)) != len(items):
            raise ValueError("duplicate vocabulary")
        self.champions, self.items = list(champions), list(items)
        self.champion_index = {v:i+1 for i,v in enumerate(champions)}
        self.item_index = {v:i+1 for i,v in enumerate(items)}
        self.semantics = _validate_semantics(champions, semantics)
        self.config = dict(width=width,layers=layers,heads=heads,ff=ff)
        self.width = width
        self.champion = nn.Embedding(len(champions)+1,16)
        self.item = nn.Embedding(len(items)+1,8)
        self.unit_input = nn.Linear(29+(7 if semantics is not None else 0),width)
        self.summary = nn.Parameter(torch.zeros(width))
        layer = nn.TransformerEncoderLayer(width,heads,ff,dropout=0.,batch_first=True,
                                            norm_first=True,activation="gelu")
        self.encoder = nn.TransformerEncoder(layer,layers,norm=nn.LayerNorm(width),
                                             enable_nested_tensor=False)
        self.cell_input = nn.Sequential(nn.Linear(4,width),nn.GELU(),nn.Linear(width,width))
        self.cell_index = nn.Embedding(28,width)
        self.initial = nn.Linear(width,width)
        self.query = nn.Sequential(nn.Linear(3*width,width),nn.GELU(),nn.LayerNorm(width),
                                   nn.Linear(width,width))
        self.recurrent = nn.GRUCell(2*width,width)
        self.value_head = nn.Sequential(nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1))

    def tensorize(self, encoded):
        if not encoded:
            raise ValueError("empty formation batch")
        n = max(len(e["units"]) for e in encoded)
        k = max(1,max((len(u["itemIds"]) for e in encoded for u in e["units"]),default=0))
        c = max(len(e["cells"]) for e in encoded)
        ids,items,imask,features,pad,cell_features,cell_ids,cell_valid,counts = [],[],[],[],[],[],[],[],[]
        feature_count = 5+(7 if self.semantics is not None else 0)
        for e in encoded:
            m = len(e["units"])
            ids.append([self.champion_index.get(u["championId"],0) for u in e["units"]]+[0]*(n-m))
            items.append([[self.item_index.get(i,0) for i in u["itemIds"]]+[0]*(k-len(u["itemIds"]))
                          for u in e["units"]]+[[0]*k for _ in range(n-m)])
            imask.append([[True]*len(u["itemIds"])+[False]*(k-len(u["itemIds"])) for u in e["units"]]
                         +[[False]*k for _ in range(n-m)])
            features.append([[u["star"]/3,u["x"]/6,u["y"]/7,float(u["own"]),len(u["itemIds"])/3]
                             +_semantic_vector(u["championId"],self.semantics) for u in e["units"]]
                            +[[0.]*feature_count for _ in range(n-m)])
            pad.append([False]*(m+1)+[True]*(n-m))
            cell_features.append([[x/6,y/3,float(y%2),(x+0.5*(y%2))/6.5] for x,y in e["cells"]]
                                 +[[0.,0.,0.,0.] for _ in range(c-len(e["cells"]))])
            cell_ids.append([y*7+x for x,y in e["cells"]]+[0]*(c-len(e["cells"])))
            cell_valid.append([True]*len(e["cells"])+[False]*(c-len(e["cells"])))
            counts.append(e["own_count"])
        # Construct each tensor once, not one tensor/transfer per unit or action.
        device = self.champion.weight.device
        data = (ids,items,imask,features,pad,cell_features,cell_ids,cell_valid,counts)
        types = (torch.long,torch.long,torch.bool,torch.float32,torch.bool,torch.float32,
                 torch.long,torch.bool,torch.long)
        return tuple(torch.tensor(v,dtype=d).to(device) for v,d in zip(data,types))

    def forward(self, batch, candidates=1, *, choices=None, greedy=False, generator=None):
        ids,items,imask,f,pad,cf,ci,valid,counts = batch
        b = ids.shape[0]
        # n is bounded by the tensorized public board; one host sync per decode.
        steps = int(counts.max().item())
        if type(candidates) is not int or candidates < 1:
            raise ValueError("invalid formation candidate count")
        if choices is not None and (choices.dtype != torch.long or choices.shape != (b,candidates,steps)):
            raise ValueError("forced formation shape mismatch")
        tokens = self.unit_input(torch.cat((self.champion(ids),
                 (self.item(items)*imask.unsqueeze(-1)).sum(2),f),-1))
        encoded = self.encoder(torch.cat((self.summary.expand(b,1,-1),tokens),1),
                               src_key_padding_mask=pad)
        context = encoded[:,0]
        values = self.value_head(context).squeeze(-1)
        keys = self.cell_input(cf)+self.cell_index(ci)
        expand = lambda t: t.repeat_interleave(candidates,dim=0)
        context,units,keys,valid,counts = map(expand,(context,encoded[:,1:],keys,valid,counts))
        state = torch.tanh(self.initial(context))
        available = valid.clone()
        chosen,log_probs,entropies = [],[],[]
        forced = choices.reshape(b*candidates,steps) if choices is not None else None
        invalid = torch.zeros(b*candidates,dtype=torch.bool,device=ids.device)
        idx = torch.arange(b*candidates,device=ids.device)
        # Padded steps use an ignored dummy action. All active rows keep masks.
        for step in range(steps):
            active = counts > step
            unit = units[:,step]
            q = self.query(torch.cat((unit,context,state),-1))
            logits = torch.einsum("bch,bh->bc",keys,q)/math.sqrt(self.width)
            legal = available & active.unsqueeze(-1)
            legal[:,0] |= ~active
            dist = Categorical(logits=logits.masked_fill(~legal,float("-inf")))
            if forced is not None:
                pick = forced[:,step]
                in_range = (pick>=0)&(pick<keys.shape[1])
                safe = pick.clamp(0,keys.shape[1]-1)
                invalid |= (active & (~in_range | ~legal[idx,safe])) | (~active & (pick != -1))
                pick = torch.where(active,safe,torch.zeros_like(safe))
                # Avoid NaN in error path; reject before returning.
                pick = torch.where(legal[idx,pick],pick,dist.probs.argmax(-1))
            elif greedy:
                pick = dist.probs.argmax(-1)
            else:
                pick = torch.multinomial(dist.probs,1,generator=generator).squeeze(-1)
            chosen.append(torch.where(active,pick,torch.full_like(pick,-1)))
            log_probs.append(torch.where(active,dist.log_prob(pick),torch.zeros_like(logits[:,0])))
            entropies.append(torch.where(active,dist.entropy(),torch.zeros_like(logits[:,0])))
            updated = self.recurrent(torch.cat((unit,keys[idx,pick]),-1),state)
            state = torch.where(active.unsqueeze(-1),updated,state)
            available = available & ~(torch.nn.functional.one_hot(pick,keys.shape[1]).bool()
                                      & active.unsqueeze(-1))
        if forced is not None and bool(invalid.any()):
            raise ValueError("forced formation violated native candidate mask")
        return (torch.stack(chosen,-1).reshape(b,candidates,steps),
                torch.stack(log_probs,-1).sum(-1).reshape(b,candidates),
                (torch.stack(entropies,-1).sum(-1)/counts.clamp(min=1)).reshape(b,candidates),
                values)

    def save(self,path,metadata=None):
        torch.save({"schema":SCHEMA,"champions":self.champions,"items":self.items,
                    "semantics":self.semantics,"config":self.config,"weights":self.state_dict(),
                    "metadata":metadata or {}},path)

    @classmethod
    def load(cls,path,device="cpu"):
        data=torch.load(path,map_location="cpu",weights_only=True)
        if data["schema"]!=SCHEMA:
            raise ValueError("unsupported formation checkpoint")
        model=cls(data["champions"],data["items"],data["semantics"],**data["config"])
        model.load_state_dict(data["weights"])
        return model.to(device).eval()


def group_advantages(rewards):
    """Leave-one-out baseline; each row is one matchup with common RNG."""
    if rewards.ndim!=2 or rewards.shape[1]<2 or not torch.isfinite(rewards).all():
        raise ValueError("group rewards require finite B x K, K >= 2")
    return rewards-(rewards.sum(1,keepdim=True)-rewards)/(rewards.shape[1]-1)


def reinforce_loss(log_probs,rewards,entropy,entropy_coef=0.001):
    adv=group_advantages(rewards).detach()
    return -(log_probs*adv).mean()-entropy_coef*entropy.mean()
