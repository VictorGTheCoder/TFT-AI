"""Compact frozen roster pools and on-demand source-pinned matchups."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import random

from .corpus import (MANIFEST_PATH, TRAIT_PATH, _champion_catalog, _json_bytes,
                     _resource, _sha256, _unit, fresh_pilot_scenario, _native_pilot_traits)
from .generalization_corpus import (partition_rosters, validate_partitions, roster_key,
                                    scoped_champions, fixture_positions, SPLITS, BACKLINE)
from .positioning_generalization import load_corpus, seed_for
from .runtime import verify_installed, package_root

SCHEMA = "tft.constructive-roster-pool.v1"


def sources():
    # This is input authoring, not execution. Every fight independently requires
    # the full installed runtime through FixedMatchup/native_package.
    verify_installed(source_only=True)
    root = package_root()
    raw, manifest_id = _resource(root,MANIFEST_PATH)
    manifest=json.loads(raw)
    catalog,bindings,resources=_champion_catalog(root,manifest)
    traits,trait_id=_resource(root,TRAIT_PATH)
    champions,excluded,layers=scoped_champions(catalog,bindings,json.loads(traits))
    base=fresh_pilot_scenario(root)
    return root,base,champions,excluded,[manifest_id,*resources,trait_id]


def make_pool(seed, train_rosters=2000, validation_rosters=200, test_rosters=200,
              exclude_corpora=(), exclude_pools=()):
    root,base,champions,excluded,resources=sources()
    forbidden=set()
    hashes=[]
    for directory in exclude_corpora:
        previous,_=load_corpus(directory)
        forbidden.update(roster_key(r["champions"]) for r in previous["rosters"])
        hashes.append(_sha256((Path(directory)/"corpus.json").read_bytes()))
    pool_hashes=[]
    for path in exclude_pools:
        raw=Path(path).read_bytes()
        previous=json.loads(raw)
        validate_pool(previous,champions,base,resources)
        forbidden.update(roster_key(r["champions"]) for r in previous["rosters"])
        pool_hashes.append(_sha256(raw))
    counts=dict(train=train_rosters,validation=validation_rosters,test=test_rosters)
    rosters=partition_rosters(champions,counts,seed,forbidden)
    pool={"schema":SCHEMA,"seed":seed,"ruleset":base["ruleset"],
          "bundleSha256":base["bundleSha256"],"sourceResources":resources,
          "excluded_champions":excluded,"champions":sorted(champions),
          "excluded_corpus_sha256":hashes,"excluded_pool_sha256":pool_hashes,"excluded_rosters":[list(k) for k in sorted(forbidden)],
          "counts":counts,"rosters":rosters,
          "scope":"Unique 3-5-unit rosters, cost 1/2, stars 1/2, no equipment/augments; dynamic same-size matchups within split"}
    validate_pool(pool,champions,base,resources)
    return pool


def validate_pool(pool, champions, base, resources):
    if (pool["schema"]!=SCHEMA or pool["ruleset"]!=base["ruleset"]
            or pool["bundleSha256"]!=base["bundleSha256"]
            or pool["sourceResources"]!=resources or pool["champions"]!=sorted(champions)):
        raise ValueError("pool source identity changed")
    validate_partitions(pool["rosters"])
    forbidden={roster_key(r) for r in pool["excluded_rosters"]}
    counts=Counter()
    training=set()
    for r in pool["rosters"]:
        key=roster_key(r["champions"])
        if (key in forbidden or not 3<=len(key)<=5 or not set(key)<=set(champions)
                or r["id"]!="roster-"+_sha256(_json_bytes(key))[:16]
                or not any(champions[c]["combatRole"]=="Tank" for c in key)
                or not any(champions[c]["combatRole"] in BACKLINE for c in key)):
            raise ValueError("invalid/excluded roster in pool")
        counts[r["split"]]+=1
        if r["split"]=="train":
            training.update(key)
    if dict(counts)!=pool["counts"] or training!=set(champions):
        raise ValueError("roster pool coverage differs")


class MatchupFactory:
    """No fight outcomes are used to generate a scenario or opponent schedule."""
    def __init__(self,pool):
        self.root,self.base,self.champions,_,self.resources=sources()
        validate_pool(pool,self.champions,self.base,self.resources)
        self.pool=pool
        self.rosters={r["id"]:r for r in pool["rosters"]}
        self.folds={s:sorted((r for r in pool["rosters"] if r["split"]==s),key=lambda r:r["id"])
                    for s in SPLITS}
        self.buckets=defaultdict(list)
        self.cost={}
        for r in pool["rosters"]:
            self.cost[r["id"]]=sum(self.champions[c]["cost"] for c in r["champions"])
            self.buckets[r["split"],len(r["champions"])].append(r)
        self.traits_hash=next(r["sha256"] for r in self.resources if r["path"]==TRAIT_PATH)

    @lru_cache(maxsize=4)
    def train_order(self,cycle):
        order=list(self.folds["train"])
        random.Random(seed_for(self.pool["seed"],"pool","train-cycle",cycle)).shuffle(order)
        return order

    def spec(self,split,index):
        if split not in SPLITS or type(index) is not int or index<0:
            raise ValueError("invalid matchup split/index")
        fold=self.folds[split]
        if split=="train":
            cycle,i=divmod(index,len(fold))
            own=self.train_order(cycle)[i]
            pairing_index=index
        else:
            if index>=2*len(fold):
                raise ValueError("holdout schedule has exactly two variants per A roster")
            own=fold[index//2]
            pairing_index=index//2
        rng=random.Random(seed_for(self.pool["seed"],split,"pairing",pairing_index))
        candidates=[r for r in self.buckets[split,len(own["champions"])] if r["id"]!=own["id"]]
        near=[r for r in candidates if abs(self.cost[r["id"]]-self.cost[own["id"]])<=1]
        if not near:
            nearest=min(abs(self.cost[r["id"]]-self.cost[own["id"]]) for r in candidates)
            near=[r for r in candidates if abs(self.cost[r["id"]]-self.cost[own["id"]])==nearest]
        enemy=rng.choice(sorted(near,key=lambda r:r["id"]))
        variant=rng.choice(("structured","random")) if split=="train" else ("structured","random")[index%2]
        return {"id":f"{split}-{index:08d}","split":split,"index":index,
                "own_roster":own["id"],"opponent_roster":enemy["id"],"variant":variant,
                "scenario_seed":seed_for(self.pool["seed"],split,"scenario",pairing_index)}

    @lru_cache(maxsize=32)
    def _traits(self,names):
        traits=_native_pilot_traits(self.root,self.base["ruleset"],frozenset(names))
        if traits["provenance"]["sourceDefinitionsSha256"]!=self.traits_hash:
            raise ValueError("source trait pin changed")
        return traits

    def scenario(self,spec):
        # Recompute the schedule, not merely trust supplied split labels.
        if spec!=self.spec(spec["split"],spec["index"]):
            raise ValueError("matchup does not match frozen procedural schedule")
        a,b=(self.rosters[spec[k]]["champions"] for k in ("own_roster","opponent_roster"))
        rng=random.Random(spec["scenario_seed"])
        n=len(a)
        stars=rng.randrange(n+1)
        a_two,b_two=set(rng.sample(a,stars)),set(rng.sample(b,stars))
        apos=fixture_positions(a,self.champions,1,rng)
        structured=fixture_positions(b,self.champions,2,rng)
        random_b=fixture_positions(b,self.champions,2,rng,True)
        if random_b==structured:
            random_b=random_b[1:]+random_b[:1]
        bpos=structured if spec["variant"]=="structured" else random_b
        scenario=deepcopy(self.base)
        scenario["schemaVersion"]=1
        scenario["metadata"]={"generatorSeed":spec["scenario_seed"],"combatSeed":0}
        scenario["teams"]=[{"units":[_unit(name.removeprefix("set19:"),2 if name in upgraded else 1,
                                   position,team,i) for i,(name,position) in enumerate(zip(roster,positions),1)]}
                           for team,roster,upgraded,positions in ((1,a,a_two,apos),(2,b,b_two,bpos))]
        names=tuple(sorted({t for c in a+b for t in self.champions[c]["traits"]}))
        scenario["combatTraits"]=deepcopy(self._traits(names))
        return scenario
