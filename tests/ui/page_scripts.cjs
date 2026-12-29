// Execute the actual page scripts in document order in the existing offline DOM.
const fs = require('fs');
const path = require('path');
const vm = require('vm');

module.exports = function runPageScripts(html, context, {chatOnly = false} = {}) {
  const sources = [...html.matchAll(/<script(?: src="([^"]+)")?>([\s\S]*?)<\/script>/g)];
  const scripts = chatOnly ? sources.slice(sources.findIndex(s => s[1] === '/session-setup.js')) : sources;
  for (const [, url, inline] of scripts) {
    if (url && !/^\/[a-z-]+\.js$/.test(url)) throw Error('Unexpected local script: ' + url);
    const file = url && path.join(__dirname, '../../adaptive_explanations/web/static',
                                  url.slice(1).replaceAll('-', '_'));
    vm.runInContext(file ? fs.readFileSync(file, 'utf8') : inline, context,
                    {filename: url || 'inline-script.js'});
  }
};
