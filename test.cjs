const fs=require('fs'),assert=require('assert');
const elements={'#t':{value:50},'#cards':{},'#value':{}};
global.document={querySelector:s=>elements[s]};
require('vm').runInThisContext(fs.readFileSync('index.html','utf8').split('<script>')[1].split('</script>')[0]);
let last=[0,0];
for(let i=1;i<=99;i++){
 elements['#t'].value=i;
 elements['#t'].oninput();
 const html=elements['#cards'].innerHTML;
 const misses=[...html.matchAll(/(\d+) missed/g)].map(m=>Number(m[1]));
 assert(misses.length===2 && misses.every((v,j)=>v>=last[j]));
 last=misses;
 if(i===50)console.log(html.match(/\d+ missed · \d+ false alarms/g));
}
