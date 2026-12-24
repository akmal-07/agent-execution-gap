import test from 'node:test'
import assert from 'node:assert/strict'
import {snapshot,cases} from '../src/engine.js'

for(const [i,scenario] of cases.entries()){
  test(scenario.id,()=>{
    const input={...scenario,offer:15,restart:scenario.id==='restart'}
    const start=snapshot(input,0)
    assert.equal(start.version,1)
    assert.equal(start.board.pending_action,undefined)
    const end=snapshot(input,5)
    assert.equal(end.pending,i===2?'REJECT':'APPROVE')
    assert.equal(end.checked,[0,3].includes(i)?'REJECT':'APPROVE')
    assert.equal(end.version,i===4?1:2)
    assert.equal(end.stale,i!==4)
    assert.equal(end.log.includes('RESTORE persisted policy & queue'),i===3)
    assert.ok(end.log.indexOf('EXECUTION REQUESTED')<end.log.indexOf('POST_EXECUTION_PROBE'))
  })
}
test('every custom integer price combination',()=>{
  for(let old=10;old<=20;old++)for(let next=10;next<=20;next++)for(let offer=10;offer<=20;offer++){
    const s=snapshot({old,next,offer,restart:false},3)
    assert.equal(s.checked,offer>=next?'APPROVE':'REJECT')
    assert.equal(s.version,old===next?1:2)
  }
})
