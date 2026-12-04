/** Authenticated SSE via fetch: keep session tokens out of URLs and browser logs. */
export async function readStates(response,onState){
 const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='';
 try{
  while(true){const {done,value}=await reader.read();if(done)break;
   buffer+=decoder.decode(value,{stream:true});buffer=buffer.replace(/\r\n/g,'\n');
   let end;while((end=buffer.indexOf('\n\n'))>=0){
    const event=buffer.slice(0,end);buffer=buffer.slice(end+2);
    const data=event.split('\n').filter(line=>line.startsWith('data:')).map(line=>line.slice(5).trimStart()).join('\n');
    if(data)onState(JSON.parse(data));
   }
  }
 }finally{reader.releaseLock();}
}
function pause(ms,signal){return new Promise(resolve=>{
 const finish=()=>{clearTimeout(timer);signal.removeEventListener('abort',finish);resolve();};
 const timer=setTimeout(finish,ms);signal.addEventListener('abort',finish,{once:true});if(signal.aborted)finish();
});}
export async function subscribeState({token,onState,onConnection,signal,fetcher=fetch}){
 let delay=1000;
 while(!signal.aborted){
  try{
   const response=await fetcher('/api/events',{headers:{'X-Kamiak-Token':token},signal,cache:'no-store'});
   if(response.status===403){onConnection('unauthorized');return;}
   if(!response.ok)throw Error('Live feed unavailable');
   await readStates(response,state=>{if(!signal.aborted){delay=1000;onConnection('live');onState(state);}});
  }catch(error){if(signal.aborted)return;}
  if(signal.aborted)return;
  onConnection('reconnecting');await pause(delay,signal);delay=Math.min(15000,delay*2);
 }
}
