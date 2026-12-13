/* Lab OS reproduce entry. All instruments, data and replays are simulated. No real hardware was used. */
import '../css/site.css';
import '../css/all-stage.css';
import '../css/design.css';
import '../js/site.js';
import '../js/all-stage.js';

const consoleReplay = document.querySelector('[data-terminal-cast]');
if (consoleReplay) {
  import('../js/terminal-cast.js').then(({ mountTerminalCast }) => mountTerminalCast(consoleReplay)).catch(() => {
    consoleReplay.textContent = 'Playback is unavailable. The recording and replay command above are still available.';
  });
}
