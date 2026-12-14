/* Lab OS team entry. All instruments, data and replays are simulated. No real hardware was used. */
import '../css/site.css';
import '../css/all-stage.css';
import '../css/design.css';
import '../css/team.css';
import '../js/site.js';

async function loadPhotoCredits() {
  const response = await fetch(new URL('./exhibits/CREDITS.json', document.baseURI));
  if (!response.ok) throw new Error(`Photo credits request failed: ${response.status}`);
  const credits = await response.json();
  if (!credits.length) return;

  const list = document.querySelector('#photo-credits');
  const rows = document.createDocumentFragment();

  for (const { title, source_url, author, license, license_url } of credits) {
    const row = document.createElement('li');
    const link = document.createElement('a');
    link.href = source_url;
    link.textContent = title;
    const terms = document.createElement('a');
    terms.href = license_url;
    terms.textContent = license;
    row.append(link, ` by ${author} · `, terms);
    rows.append(row);
  }

  list.append(rows);
  document.querySelector('#exhibit-photo-note').hidden = false;
}

loadPhotoCredits().catch(error => console.error(error));
