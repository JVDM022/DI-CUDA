import {test} from 'node:test';
import assert from 'node:assert/strict';
import {jobSummary,shouldRefresh} from '../../web/src/jobs.mjs';
const jobs={'101':{role:'Phase 1'},'102':{role:'Phase 2'},'103':{role:'Merge'}};
test('progress counts successful jobs, not running time',()=>{
 assert.deepEqual(jobSummary(jobs,{'101':['COMPLETED','01:00','0:0'],'102':['RUNNING','02:00','0:0'],'103':['PENDING','00:00','0:0']}),{total:3,succeeded:1,terminal:1,active:true,percent:33});
 assert.equal(jobSummary(jobs).percent,0);
 assert.equal(jobSummary({}).active,false);
});
test('terminal failures stop automatic polling without indicating success',()=>{
 const result=jobSummary(jobs,{'101':['COMPLETED','','1:0'],'102':['CANCELLED by 123','','0:0'],'103':['TIMEOUT','','0:0']});
 assert.equal(result.active,false);assert.equal(result.succeeded,0);
 assert.equal(jobSummary({'1':{}},{'1':['COMPLETED','','0:0']}).percent,100);
});
test('refresh waits two seconds and pauses during actions, when disabled or when finished',()=>{
 const ready={enabled:true,busy:false,total:3,active:true,lastAttempt:1000,now:3000};
 assert.equal(shouldRefresh(ready),true);
 for(const change of [{now:2999},{busy:true},{enabled:false},{total:0},{active:false}])assert.equal(shouldRefresh({...ready,...change}),false);
});
