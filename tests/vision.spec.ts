import {expect,test} from '@playwright/test';
import {readFile} from 'node:fs/promises';
import {unzipSync,strFromU8} from 'fflate';

test('Vision Trainer packages a real Linux folder with only the chosen rules',async({page})=>{
  await page.goto('./#vision');
  const lab=page.getByRole('dialog',{name:'Vision Trainer'});
  await expect(lab.getByText('FORGE 3.0',{exact:true})).toBeVisible();
  await lab.getByRole('button',{name:'Freeze'}).click();
  const canvas=lab.getByLabel('Draw reward regions');
  const bounds=await canvas.boundingBox();
  if(!bounds)throw Error('Missing region canvas');
  await page.mouse.move(bounds.x+bounds.width*.05,bounds.y+bounds.height*.09);
  await page.mouse.down();
  await page.mouse.move(bounds.x+bounds.width*.31,bounds.y+bounds.height*.13);
  await page.mouse.up();
  await expect(lab.getByText('1 region',{exact:true})).toBeVisible();
  const download=page.waitForEvent('download');
  await lab.getByRole('button',{name:'Download Linux trainer'}).click();
  const archive=await download;
  const files=unzipSync(new Uint8Array(await readFile(await archive.path())));
  expect(Object.keys(files).sort()).toEqual(['README.md','deep.py','desktop.py','forge.py','learner.py','practice.py','start.sh','vision.json','vision.py']);
  const s=JSON.parse(strFromU8(files['vision.json']));
  expect(s.profile).toBe('lite');
  expect(s.regions[0].role).toBe('bar');
  expect(s.regions[0].x).toBeCloseTo(.05,1);
  expect(s.restart).toBe(false);
  await lab.getByLabel('Restart automatically',{exact:false}).check();
  await expect(lab.getByRole('button',{name:'Download Linux trainer'})).toBeDisabled();
  await expect(lab.getByRole('alert')).toContainText('Game over');
});

test('screen picker cancellation is recoverable and disconnect closes the test track',async({page})=>{
  await page.addInitScript(()=>{
    let denied=true;
    Object.defineProperty(navigator.mediaDevices,'getDisplayMedia',{value:async()=>{
      if(denied){denied=false;throw new Error('declined');}
      const c=document.createElement('canvas');
      const media=c.captureStream(5);
      const track=media.getVideoTracks()[0],stop=track.stop.bind(track);
      track.stop=()=>{stop();document.body.dataset.forgeCapture=track.readyState;};
      const ctx=c.getContext('2d')!;
      const timer=setInterval(()=>{ctx.fillRect(0,0,30,30);if(track.readyState==='ended')clearInterval(timer);},60);
      return media;
    }});
  });
  await page.goto('./');
  await page.getByRole('button',{name:'Vision Trainer',exact:true}).click();
  const lab=page.getByRole('dialog',{name:'Vision Trainer'});
  await lab.getByRole('button',{name:'Select window'}).click();
  await expect(lab.getByRole('alert')).toContainText('cancelled');
  await lab.getByRole('button',{name:'Select window'}).click();
  await expect(lab.getByText(/Sharing · preview only/)).toBeVisible();
  await lab.getByRole('button',{name:'Disconnect'}).click();
  await expect(page.locator('body')).toHaveAttribute('data-forge-capture','ended');
});

test('small screens can watch, take over, train and use the racing starter',async({page})=>{
  await page.setViewportSize({width:375,height:780});
  await page.goto('./#vision');
  const lab=page.getByRole('dialog',{name:'Vision Trainer'});
  const button=(name:string)=>lab.getByRole('button',{name,exact:true});
  await expect(button('Practice library')).toBeVisible();
  expect(await lab.evaluate(el=>el.scrollWidth<=el.clientWidth+1)).toBe(true);
  await button('Practice library').click();
  await button('Vector Run').click();
  await button('Watch agent').click();
  await expect(lab.getByRole('status')).toHaveText('AI playing');
  await button('Take control').click();
  await expect(lab.getByRole('status')).toHaveText('You playing');
  await button('Pause').click();
  await button('Train from scratch').click();
  await expect(lab.getByText('200 episodes',{exact:true})).toBeVisible();
  await button('Restore starter').click();
  await expect(lab.getByText('900 episodes',{exact:true})).toBeVisible();
  expect(await lab.evaluate(el=>el.scrollWidth<=el.clientWidth+1)).toBe(true);
  await button('Racing & Game Lab').click();
  await page.getByRole('button',{name:'Play trained starter'}).click();
  await expect(page.getByRole('dialog',{name:'Game Lab'}).getByRole('status')).toHaveText('AI playing');
});
