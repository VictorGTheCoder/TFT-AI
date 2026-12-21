"""Direct placement RL with batched GPU decisions and native CPU group fights.

No search teacher, imitation data or simulator rules live here. A formation
is one composite action; all K candidates in a matchup use the same combat
root. Separate algorithms share the exact procedural schedule and root map.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import time

from .formation_pool import make_pool, MatchupFactory
from .formation_policy import FormationPolicy, encode_formation, decode_layout, reinforce_loss
from .positioning_generalization import aggregate, _brief, seed_for, identity
from .positioning_task import FixedMatchup, layout, layout_hash, roster, write_json
from .formation_batch import MODES, admission_receipt, evaluate_group, require_batch_api
from .positioning_transformer import catalog_semantics
from .native_api import state_hash

SCHEMA = "tft.constructive-rl.v1"
ALGORITHMS = ("group-reinforce", "ppo")
_FACTORY = None
_TASK_CACHE = OrderedDict()
_COMBAT_MODE = "individual"


def implementation():
    result = identity()
    for name in ("formation_pool.py","formation_policy.py","formation_rl.py","formation_batch.py"):
        result["files_sha256"][name]=hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
    return result


def _init_worker(pool, combat_mode="individual"):
    # Keep the native diagnostics on stderr, but not the repetitive startup
    # banner. These workers never load policy weights or use CUDA.
    fd=os.open(os.devnull,os.O_WRONLY)
    os.dup2(fd,1)
    os.close(fd)
    global _FACTORY, _COMBAT_MODE
    _FACTORY=MatchupFactory(pool)
    _COMBAT_MODE=combat_mode


def _task(spec,root,consent):
    key=(spec["id"],root,consent)
    if key not in _TASK_CACHE:
        scenario=_FACTORY.scenario(spec)
        task=FixedMatchup(scenario,allow_provisional_numeric=consent,admission_seed=root)
        _TASK_CACHE[key]=(task,state_hash(scenario))
        while len(_TASK_CACHE)>4:
            _TASK_CACHE.popitem(last=False)
    _TASK_CACHE.move_to_end(key)
    return _TASK_CACHE[key]


def _admit(job):
    spec,root,consent=job
    task,scenario_sha=_task(spec,root,consent)
    initial=task.reset(root)
    obs,mask=task.policy_inputs()
    admitted={"spec":spec,"root":root,"native_seed":task.seed_mapping[root],
              "scenario_sha256":scenario_sha,"runtime_sha256":state_hash(task.runtime),
              "fixed_sha256":task.fixed,"encoded":encode_formation(obs,mask),
              "authored":task.original_layout}
    if _COMBAT_MODE=="native-batch":
        admitted["native_batch"]=admission_receipt(task,roster(initial))
    return admitted


def _simulate(job):
    admitted,layouts,consent,mode,collect_timings=job
    started=time.monotonic()
    spec,root=admitted["spec"],admitted["root"]
    task,scenario_sha=_task(spec,root,consent)
    if (scenario_sha!=admitted["scenario_sha256"] or state_hash(task.runtime)!=admitted["runtime_sha256"]
            or task.fixed!=admitted["fixed_sha256"]):
        raise RuntimeError("native matchup identity changed between admission and combat")
    prepared=time.monotonic()
    if mode=="native-batch":
        records,diagnostics=evaluate_group(task,admitted,layouts,consent,collect_timings)
    elif mode=="individual":
        records=[]
        seconds=dict(reset=0.0,placement=0.0,terminal=0.0,receipt_validation=0.0)
        for target in layouts:
            before=time.monotonic()
            task.reset(root)
            if task.seed_mapping[root]!=admitted["native_seed"]:
                raise RuntimeError("native seed changed after allocation")
            reset=time.monotonic()
            moves=task.place(target)
            if layout_hash(layout(task.env.observe(1)))!=layout_hash(target):
                raise RuntimeError("native placement did not reproduce complete formation")
            # Only the matched diagnostic harness needs this additional replay
            # transfer and native digest; ordinary pilot transport is unchanged.
            replay=task.env.scenario if collect_timings and "native_batch" in admitted else None
            placed=time.monotonic()
            record=task.finish(root)
            finished=time.monotonic()
            record["moves"]=moves
            if replay is not None:
                record.update(native_replay_sha256=require_batch_api().PositioningEnvironment.formation_digest(replay),
                              combat_backend="cpu",combat_mode=mode)
            seconds["reset"]+=reset-before
            seconds["placement"]+=placed-reset
            seconds["terminal"]+=finished-placed
            seconds["receipt_validation"]+=time.monotonic()-finished
            records.append(record)
        diagnostics={"seconds":seconds,"calls":{"combats":len(layouts),"reset":len(layouts)}} if collect_timings else None
    else:
        raise ValueError("unknown formation combat mode")
    for record,target in zip(records,layouts):
        record.update(case_id=spec["id"],own_roster=spec["own_roster"],
                      opponent_roster=spec["opponent_roster"],variant=spec["variant"],
                      team_size=admitted["encoded"]["own_count"],index=spec["index"],
                      start_layout_hash=layout_hash(admitted["authored"]),final_layout=target,
                      forced_pass=False,repeated_states=0,
                      scenario_sha256=scenario_sha,runtime_sha256=admitted["runtime_sha256"])
    if diagnostics is not None:
        diagnostics.update(schema="tft.formation_worker_diagnostics.v1",kind="diagnostic",mode=mode)
        diagnostics["seconds"].update(task_preparation=prepared-started,worker_total=time.monotonic()-started)
    return {"records":records,"diagnostics":diagnostics}


class RootAllocator:
    """Reserve actual native 32-bit seeds before rewards; retry only collisions.

    Reuse a group's assigned root across algorithms and paired comparisons.
    Distinct groups never share a native seed. The saved receipt supports
    replay; this is not an optimizer-state resume implementation.
    """
    def __init__(self,namespace):
        self.namespace=namespace
        self.groups={}
        self.native_to_group={}
        self.roots=set()

    def admit(self,executor,specs,consent):
        if len({s["id"] for s in specs})!=len(specs):
            raise ValueError("duplicate matchup group")
        attempts={s["id"]:0 for s in specs}
        pending=list(specs)
        accepted={}
        while pending:
            jobs=[]
            for s in pending:
                prior=self.groups.get(s["id"])
                root=(prior["root"] if prior is not None else
                      seed_for(self.namespace,s["id"],"constructive-combat",attempts[s["id"]]))
                jobs.append((s,root,consent))
            next_pending=[]
            for a in executor.map(_admit,jobs):
                gid=a["spec"]["id"]
                root,native=a["root"],a["native_seed"]
                previous=self.groups.get(gid)
                receipt={k:a[k] for k in ("root","native_seed","scenario_sha256","runtime_sha256","fixed_sha256")}
                if "native_batch" in a:
                    receipt["native_batch"]=deepcopy(a["native_batch"])
                if previous is not None:
                    if previous!=receipt:
                        raise RuntimeError("replayed group does not match seed/input receipt")
                elif native in self.native_to_group or root in self.roots:
                    attempts[gid]+=1
                    if attempts[gid]>100:
                        raise RuntimeError("unable to allocate collision-free combat seed")
                    next_pending.append(a["spec"])
                    continue
                else:
                    self.groups[gid]=receipt
                    self.native_to_group[native]=gid
                    self.roots.add(root)
                accepted[gid]=a
            pending=next_pending
        return [accepted[s["id"]] for s in specs]


def run_combats(executor,admitted,layouts,consent,*,combat_mode="individual",diagnostics=None):
    if combat_mode not in MODES:
        raise ValueError("unknown formation combat mode")
    if len(admitted)!=len(layouts) or not admitted or any(not group for group in layouts):
        raise ValueError("one nonempty candidate list per admitted matchup")
    responses=list(executor.map(_simulate,[(a,l,consent,combat_mode,diagnostics is not None)
                                         for a,l in zip(admitted,layouts)]))
    if len(responses)!=len(admitted):
        raise RuntimeError("incomplete worker group responses")
    results=[row["records"] for row in responses]
    for a,group,expected in zip(admitted,results,layouts):
        if len(group)!=len(expected) or any(r["seed"]!=a["root"] or r["native_seed"]!=a["native_seed"] for r in group):
            raise RuntimeError("incomplete or mismatched group outcomes")
    if diagnostics is not None:
        diagnostics.extend(row["diagnostics"] for row in responses)
    return results


def diagnostic_summary(groups):
    """Accumulated worker CPU-wall phases; parallel sums are not learner latency."""
    result={"kind":"diagnostic","groups":len(groups),"worker_seconds_sum":{},"native_seconds_sum":{}}
    for group in groups:
        for source,destination in ((group["seconds"],result["worker_seconds_sum"]),
                                   (group.get("native",{}).get("seconds",{}),result["native_seconds_sum"])):
            for name,seconds in source.items():
                destination[name]=destination.get(name,0.0)+seconds
    return result


def _layouts(admitted,choices):
    return [[decode_layout(a["encoded"],row[:a["encoded"]["own_count"]]) for row in group]
            for a,group in zip(admitted,choices)]


def _random_layout(a,seed):
    e=a["encoded"]
    rng=random.Random(seed_for(seed,a["spec"]["id"],"random-baseline"))
    return decode_layout(e,rng.sample(range(len(e["cells"])),e["own_count"]))


def _flatten(groups):
    return [r for g in groups for r in g]


def baselines(executor,admitted,seed,consent,combat_mode="individual"):
    result={}
    for method,layouts in (("randomized_start",[[_random_layout(a,seed)] for a in admitted]),
                           ("authored",[[a["authored"]] for a in admitted])):
        result[method]=_flatten(run_combats(executor,admitted,layouts,consent,combat_mode=combat_mode))
    return result


def evaluate_model(executor,model,admitted,consent,batch_size=128,*,combat_mode="individual"):
    import torch
    result=[]
    model.eval()
    for start in range(0,len(admitted),batch_size):
        group=admitted[start:start+batch_size]
        with torch.no_grad():
            choices,*_=model(model.tensorize([a["encoded"] for a in group]),greedy=True)
        result.extend(_flatten(run_combats(executor,group,_layouts(group,choices.cpu().tolist()),consent,combat_mode=combat_mode)))
    return result


def update(model,optimizer,batch,choices,rewards,old_log,old_value,algorithm,*,entropy_coef=.001):
    import torch
    import torch.nn.functional as F
    if algorithm not in ALGORITHMS:
        raise ValueError("unknown constructive algorithm")
    model.train()
    epochs=1 if algorithm=="group-reinforce" else 3
    advantage=(rewards-old_value[:,None]).detach()
    if algorithm=="ppo":
        std=advantage.std(unbiased=False)
        if float(std)>1e-8:
            advantage=(advantage-advantage.mean())/std
    result=[]
    for _ in range(epochs):
        _,logp,entropy,value=model(batch,rewards.shape[1],choices=choices)
        if algorithm=="group-reinforce":
            loss=reinforce_loss(logp,rewards,entropy,entropy_coef)
            kl=logp.new_zeros(())
        else:
            log_ratio=logp-old_log
            ratio=log_ratio.exp()
            kl=((ratio-1)-log_ratio).mean()
            if not torch.isfinite(kl):
                raise RuntimeError("nonfinite PPO ratio")
            if float(kl.detach())>.02:
                break
            policy=-torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
            loss=policy+.5*F.mse_loss(value,rewards.mean(1))-entropy_coef*entropy.mean()
        if not torch.isfinite(loss):
            raise RuntimeError("nonfinite constructive loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
        optimizer.step()
        result.append({"loss":float(loss.detach()),"entropy":float(entropy.mean().detach()),
                       "approx_kl":float(kl.detach()),"grad_norm":float(norm)})
    if not result:
        raise RuntimeError("no optimizer update from fresh on-policy formation batch")
    return {"optimizer_steps":len(result),"updates":result}


def _report(records,reference):
    return aggregate(records,reference)


def _checkpoint(executor,model,validation,reference,out,stage,consent,plan_hash,combat_mode="individual"):
    records=evaluate_model(executor,model,validation,consent,combat_mode=combat_mode)
    report=_report(records,reference)
    model.save(out/(stage+".pt"),{"stage":stage,"plan_sha256":plan_hash})
    write_json(out/(stage+"-validation.json"),{"summary":report,"records":records})
    print(json.dumps({"stage":"validation","checkpoint":stage,"summary":_brief(report)}),flush=True)
    return report


def run_experiment(pool,output,*,consent=False,device="cuda",workers=4,seed=2026122002,
                   updates=128,groups_per_update=16,candidates=8,eval_every=32,
                   model_config=None,combat_mode="individual",phase_diagnostics=False):
    import torch
    if not consent:
        raise ValueError("explicit provisional numeric consent required")
    if combat_mode not in MODES or type(phase_diagnostics) is not bool:
        raise ValueError("invalid combat mode or phase diagnostic selection")
    if combat_mode=="native-batch":
        require_batch_api()
    if device not in ("cpu","cuda") or (device=="cuda" and not torch.cuda.is_available()):
        raise RuntimeError("requested training device unavailable")
    if any(type(v) is not int or v<1 for v in (workers,updates,groups_per_update,eval_every)) or workers>4 or type(candidates) is not int or not 2<=candidates<=32:
        raise ValueError("invalid bounded group training configuration")
    if groups_per_update*candidates>512:
        raise ValueError("pilot limits candidate batch to 512")
    torch.set_num_threads(1)
    out=Path(output).resolve()
    out.mkdir(parents=True,exist_ok=False)
    factory=MatchupFactory(pool)
    semantics=catalog_semantics(pool["champions"])
    cfg=model_config or dict(width=128,layers=4,heads=4,ff=512)
    impl=implementation()
    plan={"schema":SCHEMA,"pool_sha256":state_hash(pool),"implementation":impl,
          "seed":seed,"device":device,"torch":str(torch.__version__),"model_config":cfg,
          "algorithms":list(ALGORITHMS),"workers":workers,"updates":updates,
          "groups_per_update":groups_per_update,"candidates":candidates,"eval_every":eval_every,
          "combat_mode":combat_mode,"phase_diagnostics":phase_diagnostics,
          "timing_scope":"learner wall phases; optional worker/native sums overlap and are diagnostic, not throughput",
          "training_combats_per_algorithm":updates*groups_per_update*candidates,
          "reward":"native win +1, draw 0, loss -1; common root per matchup",
          "optimizer":{"kind":"Adam","lr":.0001,"entropy_coef":.001,"max_grad_norm":.5},
          "ppo":{"epochs":3,"clip":.2,"target_kl":.02,"critic_coef":.5,"one composite action":True},
          "selection":"highest validation macro-roster score; ties earlier checkpoint/algorithm",
          "features":"public identities, stars, item ids, role/range, enemy coordinates; no A starting coordinates",
          "test":"fresh roster pool; no test admissions or combats until selection is frozen"}
    write_json(out/"pool.json",pool)
    write_json(out/"plan.json",plan)
    plan_hash=state_hash(plan)
    allocator=RootAllocator(seed)
    reports={}
    val_specs=[factory.spec("validation",i) for i in range(2*pool["counts"]["validation"])]
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker,initargs=(pool,combat_mode)) as executor:
        print(json.dumps({"stage":"validation_admission","groups":len(val_specs)}),flush=True)
        validation=allocator.admit(executor,val_specs,consent)
        ref=baselines(executor,validation,seed,consent,combat_mode)
        write_json(out/"validation-baselines.json",
                   {k:{"records":v,"summary":_report(v,ref["randomized_start"])} for k,v in ref.items()})
        print(json.dumps({"stage":"validation_baselines","summaries":{k:_brief(_report(v,ref["randomized_start"])) for k,v in ref.items()}}),flush=True)
        for algorithm in ALGORITHMS:
            aout=out/algorithm
            aout.mkdir()
            torch.manual_seed(seed)
            model=FormationPolicy(pool["champions"],[],semantics,**cfg).to(device)
            opt=torch.optim.Adam(model.parameters(),lr=.0001)
            best=None
            best_stage=None
            history=[]
            print(json.dumps({"stage":"algorithm_start","algorithm":algorithm,
                              "parameters":sum(p.numel() for p in model.parameters())}),flush=True)
            with (aout/"groups.jsonl").open("x",buffering=1) as evidence:
                report=_checkpoint(executor,model,validation,ref["authored"],aout,"initial",consent,plan_hash,combat_mode)
                best,best_stage=report,"initial"
                for i in range(updates):
                    tick=time.monotonic()
                    specs=[factory.spec("train",n) for n in range(i*groups_per_update,(i+1)*groups_per_update)]
                    admitted=allocator.admit(executor,specs,consent)
                    t_admit=time.monotonic()
                    batch=model.tensorize([a["encoded"] for a in admitted])
                    gen=torch.Generator(device=device).manual_seed(seed_for(seed,"learner","sample",i))
                    model.eval()
                    with torch.no_grad():
                        choices,old_log,_,old_value=model(batch,candidates,generator=gen)
                        layouts=_layouts(admitted,choices.cpu().tolist())
                    t_infer=time.monotonic()
                    combat_diagnostics=[] if phase_diagnostics else None
                    records=run_combats(executor,admitted,layouts,consent,combat_mode=combat_mode,
                                        diagnostics=combat_diagnostics)
                    t_combat=time.monotonic()
                    rewards=torch.tensor([[r["reward"] for r in g] for g in records],device=device,dtype=torch.float32)
                    metrics=update(model,opt,batch,choices,rewards,old_log,old_value,algorithm)
                    if device=="cuda":
                        torch.cuda.synchronize()
                    t_update=time.monotonic()
                    for group_index,(a,g) in enumerate(zip(admitted,records)):
                        row={"update":i+1,"spec":a["spec"],
                             "root_receipt":allocator.groups[a["spec"]["id"]],"records":g}
                        if combat_diagnostics is not None:
                            row["diagnostics"]=combat_diagnostics[group_index]
                        evidence.write(json.dumps(row,separators=(",",":"))+"\n")
                    metrics.update(stage="training",algorithm=algorithm,update=i+1,
                                   combats=(i+1)*groups_per_update*candidates,
                                   training_score=float((rewards+1).mean()/2),
                                   nonconstant_groups=int((rewards.max(1).values!=rewards.min(1).values).sum()),
                                   groups=groups_per_update,admit_seconds=t_admit-tick,
                                   inference_seconds=t_infer-t_admit,combat_seconds=t_combat-t_infer,
                                   optimize_seconds=t_update-t_combat)
                    if combat_diagnostics is not None:
                        metrics["combat_diagnostics"]=diagnostic_summary(combat_diagnostics)
                    history.append(metrics)
                    print(json.dumps(metrics),flush=True)
                    if (i+1)%eval_every==0 or i+1==updates:
                        stage=f"update-{i+1:05d}"
                        report=_checkpoint(executor,model,validation,ref["authored"],aout,stage,consent,plan_hash,combat_mode)
                        if report["macro_roster_score"]>best["macro_roster_score"]:
                            best,best_stage=report,stage
            shutil.copyfile(aout/(best_stage+".pt"),aout/"best.pt")
            summary={"algorithm":algorithm,"checkpoint":best_stage,"validation":best,
                     "checkpoint_sha256":hashlib.sha256((aout/"best.pt").read_bytes()).hexdigest(),
                     "train_combats":updates*groups_per_update*candidates,"history":history,
                     "plan_sha256":plan_hash}
            write_json(aout/"training.json",summary)
            reports[algorithm]=summary
            print(json.dumps({"stage":"algorithm_complete","algorithm":algorithm,"checkpoint":best_stage,
                              "validation":_brief(best)}),flush=True)
        winner=max(ALGORITHMS,key=lambda a:reports[a]["validation"]["macro_roster_score"])
        selection={"winner":winner,"plan_sha256":plan_hash,
                   "algorithms":{a:{"checkpoint":r["checkpoint"],"checkpoint_sha256":r["checkpoint_sha256"],
                                    "validation":r["validation"]} for a,r in reports.items()}}
        write_json(out/"selection.json",selection)
        # No evaluation of losing algorithms on the reserved test.
        test_specs=[factory.spec("test",i) for i in range(2*pool["counts"]["test"])]
        test=allocator.admit(executor,test_specs,consent)
        if hashlib.sha256((out/winner/"best.pt").read_bytes()).hexdigest()!=reports[winner]["checkpoint_sha256"]:
            raise RuntimeError("selected checkpoint changed")
        model=FormationPolicy.load(out/winner/"best.pt",device)
        methods=baselines(executor,test,seed,consent,combat_mode)
        methods["selected_model"]=evaluate_model(executor,model,test,consent,combat_mode=combat_mode)
        summary={name:{"summary":_report(rows,methods["authored"]),"records":rows}
                 for name,rows in methods.items()}
        for name,r in summary.items():
            write_json(out/("test-"+name+".json"),r)
        write_json(out/"seed-receipts.json",allocator.groups)
        current=implementation()
        if current["files_sha256"]!=impl["files_sha256"] or current["engine_implementation"]!=impl["engine_implementation"]:
            raise RuntimeError("implementation changed during experiment")
        result={"schema":SCHEMA,"plan_sha256":plan_hash,"selection_sha256":state_hash(selection),
                "winner":winner,"summaries":{n:r["summary"] for n,r in summary.items()},
                "train_combats":len(ALGORITHMS)*updates*groups_per_update*candidates,
                "test_combats":sum(len(v) for v in methods.values()),"seconds":time.monotonic()-started,
                "scope":pool["scope"]+"; provisional simulator, single model seed"}
        write_json(out/"results.json",result)
        print(json.dumps({"stage":"complete","winner":winner,"summaries":{k:_brief(v) for k,v in result["summaries"].items()},
                          "seconds":result["seconds"]}),flush=True)
        return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--exclude-corpus",type=Path,action="append",default=[])
    p.add_argument("--exclude-pool",type=Path,action="append",default=[])
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--allow-provisional-numeric",action="store_true")
    p.add_argument("--combat-mode",choices=MODES,default="individual")
    p.add_argument("--phase-diagnostics",action="store_true",
                   help="Record training-update worker/native phase diagnostics outside logical receipts")
    for name,default in (("pool-seed",2026122001),("seed",2026122002),("train-rosters",2000),
                         ("validation-rosters",200),("test-rosters",200),("updates",128),
                         ("groups-per-update",16),("candidates",8),("eval-every",32),("workers",4)):
        p.add_argument("--"+name,type=int,default=default)
    args=vars(p.parse_args())
    pool=make_pool(args.pop("pool_seed"),args.pop("train_rosters"),args.pop("validation_rosters"),
                   args.pop("test_rosters"),args.pop("exclude_corpus"),args.pop("exclude_pool"))
    args["consent"]=args.pop("allow_provisional_numeric")
    run_experiment(pool,args.pop("out"),**args)


if __name__=="__main__":
    main()
