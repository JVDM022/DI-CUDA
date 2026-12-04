/** Build Mac arm64 or Windows x64 with a checksum-pinned Python runtime. */
import {packager} from './shell/node_modules/@electron/packager/dist/index.js';
import fs from 'node:fs/promises';
import path from 'node:path';
import os from 'node:os';
import crypto from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
const desktop=path.dirname(fileURLToPath(import.meta.url));
const root=path.dirname(desktop);
const windows=process.argv.includes('--windows');
const archive=process.argv.slice(2).find(arg=>arg!=='--windows');
if(!archive)throw Error('Usage: node desktop/build_desktop.mjs [--windows] PYTHON_RUNTIME.tar.gz');
const sha=crypto.createHash('sha256').update(await fs.readFile(archive)).digest('hex');
const expected=windows?'96694b50dcfde13d56e40346ddaa552a9cd650290e9b933cecf83c1d82226960':'2f11b8aa3726bdbd87dd9eb76568412faddf4f47e26913fa45d6a2e424972acd';
// Also accept the arm64 archive from python-build-standalone release 20261124.
const accepted=windows?[expected]:[expected,'9d6d9d0d85feda3f9cb4eb3e048f0fed21ed280feda087927eaa4fbc7124826f'];
if(!accepted.includes(sha))throw Error('Unexpected Python runtime checksum');
const stage=await fs.mkdtemp(path.join(os.tmpdir(),'kamiak-desktop-'));
try{
 for(const name of ['main.cjs','preload.cjs','file-dialogs.cjs','package.json'])await fs.copyFile(path.join(desktop,'shell',name),path.join(stage,name));
 const payload=path.join(stage,'payload');await fs.mkdir(path.join(payload,'desktop'),{recursive:true});
 for(const name of ['kamiak_di.py','kamiak_web.py','memory_control.py','upload_transfer.py'])await fs.copyFile(path.join(desktop,name),path.join(payload,'desktop',name));
 await fs.cp(path.join(desktop,'web-assets'),path.join(payload,'desktop','web-assets'),{recursive:true});
 await fs.mkdir(path.join(payload,'hpc'),{recursive:true});await fs.copyFile(path.join(root,'hpc/submit_two_gpu.slurm'),path.join(payload,'hpc/submit_two_gpu.slurm'));
 await fs.copyFile(path.join(root,'hpc/memory_monitor.py'),path.join(payload,'hpc/memory_monitor.py'));
 await fs.mkdir(path.join(payload,'tools'),{recursive:true});await fs.copyFile(path.join(root,'tools/merge_cobalt.py'),path.join(payload,'tools/merge_cobalt.py'));
 await fs.cp(path.join(root,'SHTdatabase-master'),path.join(payload,'SHTdatabase-master'),{recursive:true,filter:src=>!src.includes('/.git/')&&!src.endsWith('/.git')});
 for(const name of ['LICENSE'])await fs.copyFile(path.join(root,name),path.join(payload,name));
 execFileSync('tar',['-xzf',path.resolve(archive),'-C',payload]);
 const electronVersion=JSON.parse(await fs.readFile(path.join(desktop,'shell/node_modules/electron/package.json'),'utf8')).version;
 const builds=await packager({dir:stage,out:path.join(root,'dist/native'),name:'Kamiak DI',platform:windows?'win32':'darwin',arch:windows?'x64':'arm64',electronVersion,overwrite:true,asar:false,prune:false,appBundleId:'org.kikuchicuda.kamiak-di.react',appVersion:'0.1.0'});
 if(windows){
  const zip=path.join(root,'dist/native/Kamiak-DI-Windows-x64.zip');
  execFileSync(process.platform==='win32'?'python':'python3',['-c',
   'import pathlib,sys,zipfile; root=pathlib.Path(sys.argv[1]); z=zipfile.ZipFile(sys.argv[2],"w",zipfile.ZIP_DEFLATED); [z.write(p,p.relative_to(root.parent)) for p in root.rglob("*") if p.is_file()]; z.close()',builds[0],zip]);
  console.log('Windows portable app:',zip);
 }else console.log('Native desktop app:',path.join(builds[0],'Kamiak DI.app'));
}finally{await fs.rm(stage,{recursive:true,force:true});}
