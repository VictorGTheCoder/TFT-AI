"""Paired four-way architecture/feature ablation; choose before final test."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .positioning_generalization import (
    _load_prepared, _rank, _same_implementation, _specs, evaluate, train,
)
from .positioning_transformer import VARIANTS
from .positioning_task import write_json
from .native_api import state_hash

SCHEMA = "tft.positioning-ablation.v1"


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def comparable(plans):
    """Architecture and public semantic features are the only allowed changes."""
    if set(plans) != set(VARIANTS):
        raise ValueError("ablation requires exactly the four declared variants")
    common = None
    semantics = None
    for variant in VARIANTS:
        plan = plans[variant]
        if plan.get("model_variant") != variant:
            raise ValueError("plan's model variant differs from its ablation slot")
        features = plan.get("semantic_features")
        if variant.endswith("-semantic"):
            if not features:
                raise ValueError("semantic ablation lacks its pinned features")
            if semantics is not None and semantics != features:
                raise ValueError("semantic variants must use identical features")
            semantics = features
        elif features is not None:
            raise ValueError("minimalist variant contains semantic features")
        comparable_plan = {k:v for k,v in plan.items()
                           if k not in ("model_variant","semantic_features")}
        if common is not None and common != comparable_plan:
            raise ValueError("ablation plans differ outside architecture/features")
        common = comparable_plan
    return common


def select_by_validation(reports):
    if set(reports) != set(VARIANTS):
        raise ValueError("missing model validation report")
    # Stable tie break favors the simpler/earlier variant.
    return max(VARIANTS, key=lambda name:_rank(reports[name]))


def run_ablation(prepared_directory, output, *, consent=False, workers=2,
                 max_moves=8, bc_epochs=30, ppo_episodes=4096,
                 ppo_batch=128, seed=2026121803, device="cpu"):
    prepared_directory, output = Path(prepared_directory).resolve(), Path(output).resolve()
    prep, prepared, cases = _load_prepared(prepared_directory)
    # A comparison is research, not a production fidelity claim. Never use a
    # previously consumed test set; the generator can exclude old corpora.
    test_roots = {str(s["root"]) for s in _specs([c for c in cases if c["split"]=="test"],
                                               prep["config"]["seed"],"test")}
    output.mkdir(parents=True,exist_ok=False)
    plan = {"schema":SCHEMA,"prepared_sha256":state_hash(prepared),
            "variants":list(VARIANTS),"device":device,"seed":seed,
            "max_moves":max_moves,"bc_epochs":bc_epochs,"ppo_episodes":ppo_episodes,
            "ppo_batch":ppo_batch,"workers":workers,
            "selection":"validation macro score, fewer forced passes, fewer moves; then simpler variant"}
    write_json(output/"ablation-plan.json",plan)
    plans, chosen, reports = {}, {}, {}
    for variant in VARIANTS:
        run = output/variant
        print(json.dumps({"stage":"ablation_train","variant":variant}),flush=True)
        result = train(prepared_directory,run,consent=consent,workers=workers,max_moves=max_moves,
                       bc_epochs=bc_epochs,ppo_episodes=ppo_episodes,ppo_batch=ppo_batch,
                       seed=seed,variant=variant,device=device)
        p = json.loads((run/"plan.json").read_text())
        if result["plan_sha256"] != state_hash(p) or p["prepared_sha256"] != plan["prepared_sha256"]:
            raise ValueError("ablation run does not match its frozen plan")
        _same_implementation(result["implementation"])
        if test_roots & set(result["seed_mapping"]):
            raise ValueError("training accessed a reserved test root")
        if _digest(run/"best.pt") != result["checkpoint_sha256"]:
            raise ValueError("ablation checkpoint changed")
        plans[variant],chosen[variant],reports[variant] = p,result,result["validation"]
    comparable(plans)
    winner = select_by_validation(reports)
    receipt = {"schema":SCHEMA,"plan_sha256":state_hash(plan),"winner":winner,
               "validation":reports,"runs":{name:{"stage":r["stage"],
                "training_sha256":state_hash(r),"checkpoint_sha256":r["checkpoint_sha256"]}
                for name,r in chosen.items()}}
    write_json(output/"selection.json",receipt)
    print(json.dumps({"stage":"ablation_selected","winner":winner}),flush=True)
    # Final test happens once, only for the frozen winning variant.
    result = evaluate(output/winner,output/"evaluation",workers=workers,consent=consent)
    write_json(output/"ablation-results.json",{"schema":SCHEMA,"selection_sha256":state_hash(receipt),
                                              "winner":winner,"evaluation":result})
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    for name,default in (("workers",2),("max-moves",8),("bc-epochs",30),("ppo-episodes",4096),
                         ("ppo-batch",128),("seed",2026121803)):
        parser.add_argument("--"+name,type=int,default=default)
    parser.add_argument("--allow-provisional-numeric",action="store_true")
    args=vars(parser.parse_args())
    args["consent"]=args.pop("allow_provisional_numeric")
    run_ablation(args.pop("prepared"),args.pop("out"),**args)


if __name__=="__main__":
    main()
