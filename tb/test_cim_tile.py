"""Exercise all twelve real RTL instances on the same input stream."""
from pathlib import Path
import os
import numpy as np
import cocotb
from cocotb.triggers import Timer

ALL=0xfff
MASK=(1<<320)-1
def pack(vec):
    return sum((int(x)&0xfffff)<<(20*i) for i,x in enumerate(vec))

@cocotb.test()
async def compare(d):
    path=Path(os.getenv('TILE_HEX','tile_rand.hex'))
    words=path.read_text().splitlines()
    assert len(words)>=10169
    async def tick():
        # Set controls in high phase, then hold across the entire transparent phase.
        await Timer(1,unit='ns')
        d.clk.value=0
        await Timer(2,unit='ns')
        a=int(d.accept.value)
        w=int(d.wa.value)
        r=int(d.rej.value)
        d.clk.value=1
        await Timer(2,unit='ns')
        return a,w,r

    async def load(i,s):
        d.go.value=0
        d.wr_slot.value=s
        d.wr_en.value=1
        raw=bytes.fromhex(words[i])
        for r in range(16):
            d.row.value=r
            d.wdata.value=int.from_bytes(raw[16*r:16*r+16],'little')
            assert await tick()==(0,ALL,0)
        d.wr_en.value=0

    async def run(i,s,challenge=False):
        raw=bytes.fromhex(words[i])
        w=np.frombuffer(raw[:256],dtype=np.int8).reshape(16,16).astype(np.int64)
        x=np.frombuffer(raw[256:272],dtype=np.int8).astype(np.int64)
        expected=np.frombuffer(raw[272:],dtype='>i4')
        assert np.array_equal(x@w,expected)
        planes=np.packbits(((x[None,:]>>np.arange(8)[:,None])&1).astype('uint8'),bitorder='little')
        bits=int.from_bytes(planes,'little')
        d.go.value=1
        d.slot.value=s
        for k in range(8):
            d.idx.value=k
            d.planes.value=bits>>(16*k)
            d.wr_en.value=int(challenge and k in (0,1))
            a,writes,reject=await tick()
            take=sum(7<<(3*p) for p in range(4) if k%(1<<p)==0)
            assert a==take and writes==(0xe00 if challenge and k==1 else 0)
            if challenge and k==0: assert reject==ALL
            if challenge and k==1: assert reject&0x1ff==0x1ff
            v=sum(7<<(3*p) for p in range(4) if k+(1<<p)==8)
            assert int(d.valid.value)==v
            sums=int(d.sums.value)
            if i<169:
                for p in range(4):
                    end=k+(1<<p)
                    if k%(1<<p): continue
                    target=pack((x if end==8 else x&((1<<end)-1))@w)
                    for j in range(3):
                        assert (sums>>(320*(3*p+j)))&MASK==target, (i,k,p,j,'group mismatch')
        assert sums==pack(expected)*sum(1<<(320*j) for j in range(12)), f'vector {i}'
        assert int(d.active.value)==0
        d.go.value=0
        d.wr_en.value=0

    d.clk.value=1
    for port in (d.rst_n,d.go,d.wr_en,d.wr_slot,d.slot,d.idx,d.row,d.planes,d.wdata):
        port.value=0
    await tick()
    d.rst_n.value=1
    d.go.value=1
    assert (await tick())[0]==0
    await load(0,0)
    await run(0,0)
    await load(1,1)
    await run(1,1)
    await run(0,0,True)
    await run(0,0)
    d.rst_n.value=0
    await tick()
    d.rst_n.value=1
    d.go.value=1
    d.idx.value=0
    assert (await tick())[0]==0
    for i in range(10169):
        await load(i,0)
        await run(i,0)
        if i==168 or (i-168)%1000==0:
            d._log.info('All 12 instances passed %d vectors',i+1)
