// All instruments, data and replays are simulated. No real hardware was used.
const seconds = value => `${value.toFixed(1)} s`;

export function mountConsole(status, log) {
  const state = status.querySelector('[data-console-state]');
  const clock = status.querySelector('[data-console-time]');
  const last = status.querySelector('[data-console-last]');
  log.innerHTML = `<h3>Command log</h3>
    <div role="region" aria-label="Command log">
      <table class="console-table" role="table">
        <thead role="rowgroup"><tr role="row"><th scope="col" role="columnheader">Time</th><th scope="col" role="columnheader">Command</th><th scope="col" role="columnheader">Result</th></tr></thead>
        <tbody class="console-scroll" role="rowgroup" tabindex="0"></tbody>
      </table>
    </div>`;
  const body = log.querySelector('tbody');
  const empty = body.insertRow();
  empty.setAttribute('role', 'row');
  const message = empty.insertCell();
  message.colSpan = 3;
  message.setAttribute('role', 'cell');
  message.setAttribute('aria-colspan', '3');
  message.textContent = 'No commands.';

  let scrollPending = false;
  function followTail() {
    if (scrollPending || body.scrollHeight - body.clientHeight - body.scrollTop > 1) return;
    scrollPending = true;
    queueMicrotask(() => {
      scrollPending = false;
      body.scrollTop = body.scrollHeight;
    });
  }

  return {
    state(value) {
      if (state.textContent === value) return;
      state.textContent = value;
      status.toggleAttribute('data-console-running', value === 'Running');
    },
    time(value) {
      const text = seconds(value);
      if (clock.textContent !== text) clock.textContent = text;
    },
    record(time, command, result, name = command) {
      followTail();
      empty.remove();
      const row = body.insertRow();
      row.setAttribute('role', 'row');
      const elapsed = document.createElement('samp');
      elapsed.textContent = seconds(time);
      const timeCell = row.insertCell();
      timeCell.setAttribute('role', 'cell');
      timeCell.append(elapsed);
      const code = document.createElement('code');
      code.textContent = command;
      const commandCell = row.insertCell();
      commandCell.setAttribute('role', 'cell');
      commandCell.append(code);
      const outcome = row.insertCell();
      outcome.setAttribute('role', 'cell');
      outcome.textContent = result;
      if (name !== null) last.textContent = name;
      return value => {
        followTail();
        outcome.textContent = value;
      };
    },
    clear() {
      body.replaceChildren(empty);
      body.scrollTop = 0;
      last.textContent = 'None';
    },
  };
}
