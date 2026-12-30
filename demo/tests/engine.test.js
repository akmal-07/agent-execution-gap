import test from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {snapshot,cases,benchmarkKey} from '../src/engine.js'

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

test('all presets resolve to the committed measured cases',()=>{
  const data=JSON.parse(readFileSync(new URL('../public/benchmark-summary.json',import.meta.url),'utf8'))
  const keys=cases.map(c=>benchmarkKey(c.id))
  assert.deepEqual([...keys].sort(),Object.keys(data.by_scenario).sort())
  const groups=data.by_condition_scenario
  assert.equal(Object.keys(groups).length,5)
  for(const row of Object.values(groups)){
    for(const key of keys) assert.equal(row[key].correction_propagation.n,10)
  }
  const key=benchmarkKey('price_boundary')
  assert.deepEqual(Object.keys(groups).sort().map(id=>groups[id][key].correction_propagation.k),[4,10,10,10,10])
  assert.equal(data.by_condition.D_irys_version_validation.no_action_rate.k,2)
})
