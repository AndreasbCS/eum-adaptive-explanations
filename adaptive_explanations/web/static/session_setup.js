/* One configuration controller for both chat entry points.
   Only the explicit Start action can submit the chosen API configuration. */
'use strict';
function createDialogueSetup(setCase) {
  const $=id=>document.getElementById(id);
  let catalogue=[],ready=false,busy=false,api=false,naturalAvailable=false,metadata=false;

  function selectedScenario(){
    return catalogue.find(c=>c.id+'@'+c.version===$('scenario').value);
  }
  function preview(){
    const item=selectedScenario();
    setCase(item?.label||'Configured application',item?.preview||'Start a dialogue to view the prediction case.');
  }
  function sync(){
    const natural=$('dialogueMode').value==='natural'&&naturalAvailable;
    $('scenario').disabled=busy||!ready||catalogue.length<=1;
    $('dialogueMode').disabled=busy||!ready||!naturalAvailable;
    $('condition').disabled=$('observationModel').disabled=busy||!ready;
    $('apiSetting').hidden=natural||!api;
    $('llm').disabled=busy||!ready||natural||!api;
    $('llmObs').disabled=busy||!ready||natural||!api||!$('llm').checked;
    if(!api||!$('llm').checked)$('llmObs').checked=false;
    if(!api)$('llm').checked=false;
    $('apiDisclosure').hidden=!natural;
    $('apiUnavailable').hidden=api&&naturalAvailable;
    $('apiUnavailable').textContent=!api?'OpenAI is not configured. Controlled dialogue uses response options.':
      'Natural conversation is unavailable for this application. OpenAI interpretation can still be enabled in Advanced settings.';
    $('start').disabled=busy||!ready;
  }
  function configure(c){
    if(!Array.isArray(c.scenarios))throw Error('Scenario catalog unavailable. Restart the updated server and reload this page.');
    catalogue=c.scenarios;api=!!c.openai_available;
    naturalAvailable=api&&!!c.natural_conversation_available&&catalogue.length>0;
    metadata=!!c.interactive_metadata_available;
    const select=$('scenario');select.replaceChildren();
    for(const item of catalogue){
      const o=document.createElement('option');
      o.textContent=item.label+(catalogue.filter(x=>x.id===item.id).length>1?' (v'+item.version+')':'');
      o.value=item.id+'@'+item.version;
      select.append(o);
    }
    if(catalogue.length){
      const preferred=c.default_scenario;
      select.value=preferred?preferred.id+'@'+preferred.version:'';
      if(!selectedScenario())throw Error('The server did not declare a valid default scenario.');
    }
    $('scenarioSetting').hidden=!catalogue.length;
    $('condition').value='full';
    $('observationModel').value='pen_nep';
    $('llm').checked=false;$('llmObs').checked=false;
    $('dialogueMode').value=naturalAvailable?'natural':'controlled';
    $('naturalModeOption').disabled=!naturalAvailable;
    ready=true;preview();sync();
  }
  function payload(){
    if(!ready)throw Error('Wait for the scenario catalog.');
    const selection=selectedScenario();
    if(catalogue.length&&!selection)throw Error('Choose a registered scenario.');
    const natural=$('dialogueMode').value==='natural';
    if(natural&&!naturalAvailable)throw Error('Natural conversation is unavailable.');
    const useOpenAI=natural||(api&&$('llm').checked);
    const body={condition:$('condition').value,observation_model:$('observationModel').value,
      use_openai:useOpenAI,llm_observations:!natural&&useOpenAI&&$('llmObs').checked,
      natural_conversation:natural,natural_policy_version:14,controlled_policy_version:6};
    if(selection){body.scenario_id=selection.id;body.scenario_version=selection.version;}
    if(metadata)body.interactive_metadata=true;
    return body;
  }
  $('scenario').onchange=preview;
  $('dialogueMode').onchange=sync;
  $('llm').onchange=sync;
  return {configure,payload,preview,setBusy(on){busy=on;sync();}};
}
