/** Native, movable file panels owned by Electron rather than the hidden Python app. */
const path=require('node:path');
function registerFileDialogs({ipcMain,dialog,app,getWindow,getOrigin,masterDirectory}){
 let open=false;
 ipcMain.handle('kamiak:choose-file',async(event,kind)=>{
  const window=getWindow();
  if(!window||window.isDestroyed()||event.sender!==window.webContents||event.senderFrame!==window.webContents.mainFrame||new URL(event.senderFrame.url).origin!==getOrigin())throw Error('Untrusted file chooser request');
  const extensions={ang:'ang',up:'up1',master0:'sht',master1:'sht'};
  if(kind!=='destination'&&!Object.hasOwn(extensions,kind))throw Error('Unsupported file type');
  if(open)throw Error('A file chooser is already open');
  open=true;
  try{
   if(window.isMinimized())window.restore();
   window.show();window.focus();app.focus({steal:true});
   const options={title:kind==='destination'?'Choose a folder for completed results':'Choose '+extensions[kind].toUpperCase()+' file',properties:[kind==='destination'?'openDirectory':'openFile']};
   if(kind!=='destination')options.filters=[{name:extensions[kind].toUpperCase()+' files',extensions:[extensions[kind]]}];
   if(kind.startsWith('master'))options.defaultPath=masterDirectory;
   // No parent argument: on macOS this is a standalone movable panel, not a
   // fixed sheet. Activating the owning app first brings the panel to the front.
   const result=await dialog.showOpenDialog(options);
   return result.canceled?'':result.filePaths[0]||'';
  }finally{
   open=false;
   if(!window.isDestroyed()){window.show();window.focus();}
  }
 });
 return {isOpen:()=>open};
}
module.exports={registerFileDialogs};
