/* All instruments, data and replays are simulated. No real hardware was used. */
import '../css/terminal-cast.css';

const CAST_PATH = './evidence/lab-console.cast';
const MAX_BYTES = 512 * 1024;
const MAX_RECORDS = 4096;
const MAX_RECORD_LENGTH = 16 * 1024;
const MAX_SECONDS = 600;
const MAX_TEXT_LENGTH = 96 * 1024;
const MAX_LINES = 1500;
const MAX_LINE_LENGTH = 1024;
const FETCH_TIMEOUT_MS = 12000;

async function readCast() {
  const abort = new AbortController();
  const timer = setTimeout(() => abort.abort(), FETCH_TIMEOUT_MS);
  try {
    const url = new URL(CAST_PATH, window.location.href);
    const response = await fetch(url, { mode: 'same-origin', redirect: 'error', signal: abort.signal });
    if (!response.ok || !response.body) throw new Error('Recording unavailable.');

    const reader = response.body.getReader();
    const decoder = new TextDecoder('utf-8', { fatal: true });
    let bytes = 0;
    let source = '';
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) return source + decoder.decode();
        bytes += value.byteLength;
        if (bytes > MAX_BYTES) throw new Error('Recording exceeds the byte limit.');
        source += decoder.decode(value, { stream: true });
      }
    } catch (error) {
      abort.abort();
      throw error;
    } finally {
      reader.releaseLock();
    }
  } finally {
    clearTimeout(timer);
  }
}

// Preserve the scanner state between output events, including split control strings and CRLF.
function plainOutput() {
  let mode = 'text';
  let stringEscape = false;
  let afterCR = false;
  return (input) => {
    let plain = '';
    for (let i = 0; i < input.length; i++) {
      const c = input.charCodeAt(i);
      if (mode === 'osc' || mode === 'string') {
        // OSC also permits BEL; all control strings permit ST (C1 or ESC backslash).
        if (c === 0x9c || (stringEscape && c === 0x5c) || (mode === 'osc' && c === 7) || c === 0x18 || c === 0x1a) {
          mode = 'text';
          stringEscape = false;
        } else {
          stringEscape = c === 0x1b;
        }
        continue;
      }
      if (c === 0x1b) { mode = 'escape'; continue; }
      if (c === 0x9b) { mode = 'csi'; continue; }
      if (c === 0x9d) { mode = 'osc'; continue; }
      if (c === 0x90 || c === 0x98 || c === 0x9e || c === 0x9f) { mode = 'string'; continue; }
      if (c === 0x18 || c === 0x1a || c === 0x9c) { mode = 'text'; continue; }
      if (mode === 'csi') {
        if (c >= 0x40 && c <= 0x7e) mode = 'text';
        continue;
      }
      if (mode === 'escape' || mode === 'intermediate') {
        if (mode === 'escape' && c === 0x5b) mode = 'csi';
        else if (mode === 'escape' && c === 0x5d) mode = 'osc';
        else if (mode === 'escape' && (c === 0x50 || c === 0x58 || c === 0x5e || c === 0x5f)) mode = 'string';
        else if (c >= 0x20 && c <= 0x2f) mode = 'intermediate';
        else if (c >= 0x30 && c <= 0x7e) mode = 'text';
        continue;
      }
      if (c === 13) {
        plain += '\n';
        afterCR = true;
      } else if (c === 10) {
        if (!afterCR) plain += '\n';
        afterCR = false;
      } else if (c === 9 || (c >= 0x20 && (c < 0x7f || c >= 0xa0))) {
        // Exclude invisible directional overrides and marks from the plain display.
        if (c === 0x061c || c === 0x200e || c === 0x200f || (c >= 0x202a && c <= 0x202e) || (c >= 0x2066 && c <= 0x2069)) continue;
        plain += input[i];
        afterCR = false;
      }
    }
    return plain;
  };
}

function parseCast(source) {
  const filter = plainOutput();
  const steps = [];
  const parts = [];
  let offset = 0;
  let recordCount = 0;
  let previousTime = 0;
  let textLength = 0;
  let lineCount = 1;
  let lineLength = 0;
  while (offset < source.length) {
    const newline = source.indexOf('\n', offset);
    const end = newline < 0 ? source.length : newline;
    if (++recordCount > MAX_RECORDS || end - offset > MAX_RECORD_LENGTH) throw new Error('Recording exceeds the record limits.');
    const line = source.slice(offset, end);
    offset = end + 1;
    if (recordCount === 1) {
      const header = JSON.parse(line);
      if (header?.version !== 2 || !Number.isInteger(header.width) || header.width < 1 || header.width > 512 ||
          !Number.isInteger(header.height) || header.height < 1 || header.height > 256) {
        throw new Error('Unsupported recording header.');
      }
      continue;
    }
    if (!line.trim()) continue;
    const record = JSON.parse(line);
    if (!Array.isArray(record) || typeof record[1] !== 'string') throw new Error('Invalid recording event.');
    if (record[1] !== 'o') continue;
    const [time, , output] = record;
    if (!Number.isFinite(time) || time < previousTime || time > MAX_SECONDS || typeof output !== 'string') {
      throw new Error('Invalid output event.');
    }
    previousTime = time;
    const plain = filter(output);
    if (!plain) continue;
    textLength += plain.length;
    if (textLength > MAX_TEXT_LENGTH) throw new Error('Recording exceeds the transcript limit.');
    for (let i = 0; i < plain.length; i++) {
      if (plain.charCodeAt(i) === 10) {
        lineLength = 0;
        if (++lineCount > MAX_LINES) throw new Error('Recording has too many lines.');
      } else if (++lineLength > MAX_LINE_LENGTH) {
        throw new Error('Recording line is too long.');
      }
    }
    steps.push({ at: time * 1000, end: textLength });
    parts.push(plain);
  }
  const text = parts.join('');
  if (!text.trim()) throw new Error('Recording has no readable output.');
  return { steps, text };
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

export async function mountTerminalCast(root) {
  const { steps, text } = parseCast(await readCast());
  const frame = element('div', 'terminal-cast__frame');
  const bar = element('div', 'terminal-cast__bar');
  const status = element('p', 'terminal-cast__status');
  status.setAttribute('role', 'status');
  bar.append(element('p', 'terminal-cast__label', 'Recorded output'), status);
  const output = element('pre', 'terminal-cast__output');
  output.id = 'terminal-cast-output';
  output.tabIndex = 0;
  output.setAttribute('role', 'region');
  output.setAttribute('aria-label', 'Recording output');

  const buttons = element('div', 'terminal-cast__buttons');
  buttons.setAttribute('role', 'group');
  buttons.setAttribute('aria-label', 'Recording playback');
  const button = (text, label) => {
    const control = element('button', '', text);
    control.type = 'button';
    control.setAttribute('aria-label', label);
    control.setAttribute('aria-controls', output.id);
    buttons.append(control);
    return control;
  };
  const play = button('Play', 'Play recording');
  const restart = button('Restart', 'Restart recording from the beginning');
  const step = button('Step', 'Step to the next output event');
  frame.append(bar, output, buttons);

  const transcript = element('details', 'terminal-cast__transcript');
  const transcriptText = element('pre', 'terminal-cast__text', text);
  transcriptText.tabIndex = 0;
  transcriptText.setAttribute('role', 'region');
  transcriptText.setAttribute('aria-label', 'Plain recording transcript');
  transcript.append(element('summary', '', 'Read the plain transcript'),
    element('p', 'terminal-cast__status', 'Output only. Terminal formatting and cursor movement are not reproduced.'), transcriptText);

  let next = 0;
  let elapsed = 0;
  let startedAt = 0;
  let timer;
  let playing = false;
  const ready = 'Ready. Play or step through the output.';
  const finished = 'Recording complete.';

  function showState(message) {
    play.textContent = playing ? 'Pause' : 'Play';
    play.setAttribute('aria-label', playing ? 'Pause recording' : 'Play recording');
    status.textContent = message;
  }

  function reveal(end) {
    if (end === next) return;
    const from = next === 0 ? 0 : steps[next - 1].end;
    output.append(new Text(text.slice(from, steps[end - 1].end)));
    output.scrollTop = output.scrollHeight;
    next = end;
  }

  function stop() {
    clearTimeout(timer);
    playing = false;
  }

  function reset() {
    stop();
    next = 0;
    elapsed = 0;
    output.textContent = '';
  }

  function advance() {
    elapsed = performance.now() - startedAt;
    let end = next;
    while (end < steps.length && steps[end].at <= elapsed) end++;
    reveal(end);
    if (next === steps.length) {
      stop();
      showState(finished);
    } else {
      timer = setTimeout(advance, Math.max(1, steps[next].at - elapsed));
    }
  }

  play.addEventListener('click', () => {
    if (playing) {
      elapsed = performance.now() - startedAt;
      stop();
      showState(`Paused at output ${next} of ${steps.length}.`);
      return;
    }
    if (next === steps.length) reset();
    startedAt = performance.now() - elapsed;
    playing = true;
    showState('Playing recording.');
    advance();
  });
  restart.addEventListener('click', () => {
    reset();
    showState(ready);
  });
  step.addEventListener('click', () => {
    stop();
    if (next < steps.length) {
      elapsed = steps[next].at;
      reveal(next + 1);
    }
    showState(next === steps.length ? finished : `Paused at output ${next} of ${steps.length}.`);
  });

  // Every visitor starts still. Only the Play button starts the clock.
  showState(ready);
  root.append(frame, transcript);
}
