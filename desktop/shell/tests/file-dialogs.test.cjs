const {test}=require('node:test');
const assert=require('node:assert/strict');
const {registerFileDialogs}=require('../file-dialogs.cjs');
function fixture(showOpenDialog=async()=>({canceled:false,filePaths:['/tmp/chosen.ang']})){
 let handler;const calls=[];const mainFrame={url:'http://127.0.0.1:1234/'};
 const window={webContents:{mainFrame},isDestroyed:()=>false,isMinimized:()=>false,show:()=>calls.push('show'),focus:()=>calls.push('window-focus')};
 const app={focus:options=>calls.push(['app-focus',options])};
 const dialog={showOpenDialog:async(...args)=>{calls.push(['dialog',args]);return showOpenDialog(...args);}};
 const controller=registerFileDialogs({ipcMain:{handle:(channel,fn)=>{assert.equal(channel,'kamiak:choose-file');handler=fn;}},app,dialog,getWindow:()=>window,getOrigin:()=> 'http://127.0.0.1:1234',masterDirectory:'/masters'});
 const event={sender:window.webContents,senderFrame:mainFrame};
 return {choose:kind=>handler(event,kind),handler,event,window,calls,controller};
}
test('file chooser is unparented, opens after activation, and returns chosen path',async()=>{
 const f=fixture();assert.equal(await f.choose('ang'),'/tmp/chosen.ang');
 const call=f.calls.find(x=>Array.isArray(x)&&x[0]==='dialog');
 assert.equal(call[1].length,1); // No parent window => no fixed macOS sheet.
 assert.deepEqual(call[1][0].properties,['openFile']);
 assert.deepEqual(call[1][0].filters,[{name:'ANG files',extensions:['ang']}]);
 assert.deepEqual(f.calls.slice(0,3),['show','window-focus',['app-focus',{steal:true}]]);
 assert.equal(f.controller.isOpen(),false);
});
test('directory and SHT choices use correct options',async()=>{
 const f=fixture();await f.choose('destination');await f.choose('master1');
 const options=f.calls.filter(x=>Array.isArray(x)&&x[0]==='dialog').map(x=>x[1][0]);
 assert.deepEqual(options[0].properties,['openDirectory']);assert.equal(options[1].defaultPath,'/masters');
 assert.deepEqual(options[1].filters[0].extensions,['sht']);
});
test('cancel leaves existing selection unchanged',async()=>{
 const f=fixture(async()=>({canceled:true,filePaths:[]}));assert.equal(await f.choose('up'),'');
});
test('foreign origins, frames and arbitrary chooser kinds are rejected',async()=>{
 const f=fixture();await assert.rejects(f.choose('other'),/Unsupported/);
 await assert.rejects(f.handler({...f.event,senderFrame:{url:'https://example.com'}},'ang'),/Untrusted/);
 f.event.senderFrame.url='https://example.com';await assert.rejects(f.choose('ang'),/Untrusted/);
 assert.equal(f.calls.length,0);
});
test('duplicate panels are blocked until first selection completes',async()=>{
 let finish;const f=fixture(()=>new Promise(resolve=>{finish=resolve;}));
 const first=f.choose('ang');assert.equal(f.controller.isOpen(),true);
 await assert.rejects(f.choose('up'),/already open/);
 finish({canceled:true,filePaths:[]});await first;assert.equal(f.controller.isOpen(),false);
});
test('panel errors release the busy guard and refocus the app',async()=>{
 const f=fixture(async()=>{throw Error('panel failed');});
 await assert.rejects(f.choose('ang'),/panel failed/);assert.equal(f.controller.isOpen(),false);
 assert.deepEqual(f.calls.slice(-2),['show','window-focus']);
});
