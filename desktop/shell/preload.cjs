const {contextBridge,ipcRenderer}=require('electron');
contextBridge.exposeInMainWorld('kamiakDesktop',Object.freeze({
 chooseFile:kind=>ipcRenderer.invoke('kamiak:choose-file',kind)
}));
