/* Shared message rendering and HTTP transport. Each page owns its input controls. */
'use strict';
function createChatView({workspace, isBusy, setBusy}) {
  const $ = id => document.getElementById(id);
  const statusText = {
    running: 'In progress',
    success: 'Goal satisfied',
    goal_or_property_failure: 'Ended without satisfying the goal or verification',
    budget_exhausted: 'Move budget exhausted',
    undefined_strategy: 'No eligible strategy move',
    aborted: 'Session ended'
  };

  function setCase(title, description) {
    $('caseTitle').textContent = title;
    $('caseDescription').textContent = description;
  }

  function error(e) {
    $('error').textContent = e.message || String(e);
    $('error').hidden = false;
  }

  async function request(path, body) {
    if (isBusy()) throw Error('Request already in progress');
    setBusy(true);
    $('error').hidden = true;
    try {
      const response = await fetch(path, body === undefined ? {} : {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(body)
      });
      const data = await response.json();
      if (!response.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Request rejected');
      return data;
    } finally {
      setBusy(false);
    }
  }

  function element(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function role(m) {
    if (m.agent === 'ua') {
      if (workspace && m.pending) return 'You · ' + m.pending;
      if (m.source === 'topic_guidance' || (workspace && m.source === 'model_metadata')) return 'You';
      if (m.source === 'topic_routing') return 'You · Clarification';
      return m.formal === false ? 'You · Not submitted' : 'You';
    }
    if (m.agent === 'interface') {
      if (workspace && m.source === 'model_metadata') return 'Explainer · Model context';
      if (m.source === 'topic_guidance') return 'Explainer · Available topics';
      if (m.source === 'topic_routing') return 'Explainer · Topic clarification (interface)';
      if (m.source === 'check_observation') return 'Check feedback · Interface';
      return 'Dialogue feedback · Interface';
    }
    if (m.reassessment) return 'Explainer · Reassessment';
    if (m.kind === 'check') return workspace ? 'Explainer · Understanding check' : 'Explainer · Comprehension check';
    if (m.corrective) return 'Explainer · Corrective explanation';
    return m.kind === 'clarify' ? 'Explainer · Follow-up' : 'Explainer';
  }

  function appendMessage(m) {
    const user = m.agent === 'ua';
    const row = element('div', 'message-row' + (user ? ' user' : ''));
    if (!user) row.append(element('div', 'avatar', m.agent === 'interface' ? 'i' : 'E'));
    const bubble = element('article', 'message' + (m.kind === 'check' && !user ? ' check-message' : ''));
    bubble.append(element('div', 'role', role(m)));
    bubble.append(element('div', '', m.text));
    if (m.canonical !== undefined && m.canonical !== m.text) {
      bubble.append(element('div', 'canonical', 'Interpreted as: ' + m.canonical));
    }
    row.append(bubble);
    $('messages').append(row);
    return row;
  }

  return {statusText, setCase, error, request, element, appendMessage};
}
