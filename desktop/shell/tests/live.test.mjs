import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readStates,subscribeState} from '../../web/src/live.mjs';
test('SSE parser handles split UTF-8, multiple frames and heartbeats',async()=>{
 const text=': heartbeat\n\nid: 1\nevent: state\ndata: {"notice":"Uploading α","upload":{"percent":25}}\n\ndata: {"upload":{"percent":100}}\n\n';
 const bytes=new TextEncoder().encode(text),states=[];
 const response=new Response(new ReadableStream({start(controller){for(let i=0;i<bytes.length;i+=3)controller.enqueue(bytes.slice(i,i+3));controller.close();}}));
 await readStates(response,state=>states.push(state));
 assert.equal(states.length,2);assert.equal(states[0].notice,'Uploading α');assert.equal(states[1].upload.percent,100);
});
test('feed authenticates with a header, never with a URL token',async()=>{
 const controller=new AbortController(),connections=[],states=[];
 await subscribeState({token:'private-session',signal:controller.signal,onConnection:value=>connections.push(value),onState:state=>{states.push(state);controller.abort();},fetcher:async(url,options)=>{
  assert.equal(url,'/api/events');assert.equal(options.headers['X-Kamiak-Token'],'private-session');
  return new Response('data: {"busy":false}\n\n');
 }});
 assert.deepEqual(connections,['live']);assert.deepEqual(states,[{busy:false}]);
});
test('unauthorized feeds stop and request reopening the app',async()=>{
 const connections=[];let calls=0;
 await subscribeState({token:'bad',signal:new AbortController().signal,onConnection:value=>connections.push(value),onState:()=>{},fetcher:async()=>{calls++;return new Response('',{status:403});}});
 assert.equal(calls,1);assert.deepEqual(connections,['unauthorized']);
});
test('disconnection reports reconnecting and abort cancels the retry',async()=>{
 const controller=new AbortController(),connections=[];
 await subscribeState({token:'test',signal:controller.signal,onState:()=>{},onConnection:value=>{connections.push(value);controller.abort();},fetcher:async()=>{throw Error('Connection lost');}});
 assert.deepEqual(connections,['reconnecting']);
});
