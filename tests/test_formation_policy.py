"""Constructive policy tests without native combat; real smoke is separate."""
import copy
import io

import pytest
import torch

from tft_ai.formation_policy import FormationPolicy, encode_formation, decode_layout, group_advantages
from tft_ai.formation_pool import make_pool, MatchupFactory
from tft_ai.formation_rl import RootAllocator, update
from tft_ai.positioning_generalization import seed_for


def fixture(n=3):
    own=[{"championId":chr(97+i),"star":1,"x":i,"y":3,"itemIds":[],
          "health":1000} for i in range(n)]
    enemy=[{"championId":"d","star":2,"x":2,"y":6,"itemIds":[],"health":5}]
    obs={"schemaId":"tft.observation.combat.v1","schemaVersion":1,"observerPlayerId":"p1",
         "players":[{"playerId":"p1","publicBoard":own},{"playerId":"p2","publicBoard":enemy}],
         "positioning":{"schemaId":"tft.observation.positioning.v1","playerId":"p1",
                        "units":[{"unitId":100+i,"championId":u["championId"],"x":i,"y":3,
                                  "col":i,"row":0} for i,u in enumerate(own)]}}
    mask={"schemaVersion":2,"entries":[{"action":[0],"legal":True}]+[
        {"action":[5,100+i,1,0,x,y],"legal":(x,y)!=(6,3)}
        for i in range(n) for x in range(7) for y in range(4)]}
    return obs,mask


def model():
    return FormationPolicy(list("abcd"),[],{"a":["Tank",1],"b":["Caster",4],
                           "c":["Fighter",1],"d":["Marksman",4]},width=32,layers=2,heads=4,ff=64)


def test_native_cell_mask_and_public_projection():
    obs,mask=fixture()
    e=encode_formation(obs,mask)
    assert len(e["cells"])==27 and [6,3] not in e["cells"]
    assert all("health" not in u for u in e["units"])
    other=copy.deepcopy(obs)
    other["players"][0]["publicBoard"].reverse()
    other["positioning"]["units"].reverse()
    for u in other["players"][0]["publicBoard"]:
        u["health"]=0
    assert encode_formation(other,mask)==e
    assert len(decode_layout(e,[0,1,2]))==3
    with pytest.raises(ValueError):
        decode_layout(e,[0,0,1])
    with pytest.raises(ValueError):
        decode_layout(e,[0,1,27])


def test_own_initial_positions_are_not_features():
    obs,mask=fixture()
    moved=copy.deepcopy(obs)
    for u in moved["players"][0]["publicBoard"]:
        u["y"]=2
    for r in moved["positioning"]["units"]:
        r["y"]=2
        r["row"]=1
    assert encode_formation(obs,mask)==encode_formation(moved,mask)


def test_batched_sampling_padding_and_forced_replay():
    torch.manual_seed(20)
    m=model().eval()
    rows=[encode_formation(*fixture(2)),encode_formation(*fixture(3))]
    batch=m.tensorize(rows)
    choices,logp,ent,value=m(batch,8,generator=torch.Generator().manual_seed(7))
    assert choices.shape==(2,8,3)
    assert (choices[0,:,2]==-1).all()
    for e,group in zip(rows,choices.tolist()):
        for c in group:
            decode_layout(e,c[:e["own_count"]])
    _,lp2,e2,v2=m(batch,8,choices=choices)
    torch.testing.assert_close(logp,lp2)
    torch.testing.assert_close(ent,e2)
    torch.testing.assert_close(value,v2)
    solo=m(m.tensorize(rows[:1]),8,choices=choices[:1,:,:2])
    torch.testing.assert_close(solo[1],logp[:1],rtol=1e-5,atol=1e-5)
    bad=choices.clone()
    bad[1,0,1]=bad[1,0,0]
    with pytest.raises(ValueError,match="mask"):
        m(batch,8,choices=bad)
    bad=choices.clone()
    bad[0,0,2]=0
    with pytest.raises(ValueError,match="mask"):
        m(batch,8,choices=bad)
    buf=io.BytesIO()
    m.save(buf)
    buf.seek(0)
    restored=FormationPolicy.load(buf)
    torch.testing.assert_close(restored(batch,8,choices=choices)[1],logp)


def test_group_advantages_are_leave_one_out():
    r=torch.tensor([[1.,-1.,0.],[1.,1.,1.]])
    expected=torch.tensor([[1.5,-1.5,0.],[0.,0.,0.]])
    torch.testing.assert_close(group_advantages(r),expected)
    with pytest.raises(ValueError):
        group_advantages(torch.ones(2,1))


@pytest.mark.parametrize("algorithm",["group-reinforce","ppo"])
def test_real_update(algorithm):
    torch.manual_seed(11)
    m=model()
    batch=m.tensorize([encode_formation(*fixture(2)),encode_formation(*fixture(3))])
    with torch.no_grad():
        choices,logp,_,value=m(batch,4)
    before=m.query[0].weight.detach().clone()
    rewards=torch.tensor([[1.,-1.,0.,1.],[-1.,1.,-1.,0.]])
    receipt=update(m,torch.optim.Adam(m.parameters(),lr=.0001),batch,choices,rewards,logp,value,algorithm)
    assert receipt["optimizer_steps"]>=1
    assert not torch.equal(before,m.query[0].weight)
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_compact_pool_schedule_and_split():
    pool=make_pool(93,2000,200,200)
    f=MatchupFactory(pool)
    assert len(pool["rosters"])==2400
    schedule=[f.spec("train",i) for i in range(2000)]
    assert len({s["own_roster"] for s in schedule})==2000
    assert f.spec("train",2000)==f.spec("train",2000)
    for fold in ("validation","test"):
        a,b=f.spec(fold,0),f.spec(fold,1)
        assert a["own_roster"]==b["own_roster"]
        assert a["opponent_roster"]==b["opponent_roster"]
        assert a["scenario_seed"]==b["scenario_seed"]
        sa,sb=f.scenario(a),f.scenario(b)
        assert sa["teams"][0]==sb["teams"][0]
        assert sa["teams"][1]!=sb["teams"][1]
    bad=copy.deepcopy(schedule[0])
    bad["opponent_roster"]=f.spec("test",0)["own_roster"]
    with pytest.raises(ValueError,match="schedule"):
        f.scenario(bad)


def test_native_seed_collision_reallocation_before_combat():
    class Executor:
        def map(self,fn,jobs):
            for spec,root,consent in jobs:
                native=42 if root==seed_for(7,spec["id"],"constructive-combat",0) else 43
                yield {"spec":spec,"root":root,"native_seed":native,
                       "scenario_sha256":spec["id"],"runtime_sha256":"runtime","fixed_sha256":"fixed"}
    allocator=RootAllocator(7)
    specs=[{"id":"a"},{"id":"b"}]
    a=allocator.admit(Executor(),specs,True)
    assert [r["native_seed"] for r in a]==[42,43]
    assert a==allocator.admit(Executor(),specs,True)


def test_previous_pool_excluded_in_full(tmp_path):
    import json
    previous=make_pool(194,36,9,9)
    path=tmp_path/"pool.json"
    path.write_text(json.dumps(previous))
    fresh=make_pool(194,36,9,9,exclude_pools=[path])
    keys=lambda p:{tuple(sorted(r["champions"])) for r in p["rosters"]}
    assert not keys(previous)&keys(fresh)
    assert len(fresh["excluded_pool_sha256"])==1
