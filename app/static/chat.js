(function () {
  const style = document.createElement('style');
  style.textContent = `
    .ai-chat-toggle{position:fixed;right:18px;bottom:18px;z-index:1040;border:none;border-radius:50%;width:56px;height:56px;background:linear-gradient(135deg,#3d68ff,#7aa2f7);box-shadow:0 10px 20px rgba(58,110,255,.35);cursor:pointer;display:flex;align-items:center;justify-content:center}
    .ai-chat-toggle:hover{filter:brightness(1.06);transform:translateY(-1px);transition:all .2s}
    .ai-chat-panel{position:fixed;right:18px;bottom:86px;width:320px;max-height:60vh;background:rgba(18,24,34,.96);border:1px solid rgba(122,162,247,.18);border-radius:16px;box-shadow:0 14px 40px rgba(0,0,0,.45);display:flex;flex-direction:column;overflow:hidden;z-index:1040}
    .ai-chat-header{padding:10px 12px;border-bottom:1px solid rgba(255,255,255,.06);display:flex;align-items:center;justify-content:space-between}
    .ai-chat-title{font-weight:600;font-size:.95rem}
    .ai-chat-body{padding:10px;overflow:auto;display:flex;flex-direction:column;gap:8px}
    .ai-chat-input{display:flex;gap:6px;padding:10px;border-top:1px solid rgba(255,255,255,.06)}
    .ai-chip{align-self:flex-start;max-width:86%;padding:8px 10px;border-radius:12px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08);font-size:.92rem;line-height:1.25}
    .ai-chip.me{align-self:flex-end;background:rgba(122,162,247,.12);border-color:rgba(122,162,247,.28)}
    .ai-send{background:linear-gradient(135deg,#3d68ff,#7aa2f7);border:none;border-radius:10px;padding:0 12px;color:#fff}
    .ai-hidden{display:none}
  `;
  document.head.appendChild(style);

  const toggle = document.createElement('button');
  toggle.className = 'ai-chat-toggle';
  toggle.setAttribute('aria-label','Open breast AI chat');
  toggle.innerHTML = '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg"><path d="M21 12c0 4.418-4.03 8-9 8-1.11 0-2.17-.18-3.14-.51L3 20l1.03-4.12C3.38 14.52 3 13.3 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8Z" stroke="#fff" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>';

  const panel = document.createElement('div');
  panel.className = 'ai-chat-panel ai-hidden';
  panel.innerHTML = `
    <div class="ai-chat-header">
      <div class="ai-chat-title">Breast AI Assistant</div>
      <button class="btn btn-sm btn-outline-light" data-close>&times;</button>
    </div>
    <div class="ai-chat-body" data-body>
      <div class="ai-chip">Ask about breast cancer imaging, this app’s models, or results.</div>
    </div>
    <form class="ai-chat-input" data-form>
      <input class="form-control form-control-sm" type="text" placeholder="Type your question…" data-input>
      <button class="ai-send" type="submit">Send</button>
    </form>
  `;

  document.body.appendChild(toggle);
  document.body.appendChild(panel);

  const body = panel.querySelector('[data-body]');
  const form = panel.querySelector('[data-form]');
  const input = panel.querySelector('[data-input]');
  const closeBtn = panel.querySelector('[data-close]');

  let history = [];

  function addChip(text, isMe){
    const div = document.createElement('div');
    div.className = 'ai-chip' + (isMe ? ' me' : '');
    div.textContent = text;
    body.appendChild(div);
    body.scrollTop = body.scrollHeight;
  }

  toggle.addEventListener('click', () => {
    panel.classList.toggle('ai-hidden');
    if (!panel.classList.contains('ai-hidden')) {
      input.focus();
    }
  });
  closeBtn.addEventListener('click', () => panel.classList.add('ai-hidden'));

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const message = (input.value || '').trim();
    if (!message) return;
    addChip(message, true);
    history.push({ role: 'user', content: message });
    input.value = '';

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, history })
      });
      const data = await res.json();
      const reply = data && (data.reply || data.error || 'No response');
      addChip(reply, false);
      history.push({ role: 'assistant', content: reply });
    } catch (err) {
      addChip('Network error. Please try again.', false);
    }
  });
})();


