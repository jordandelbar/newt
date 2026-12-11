document.getElementById("mdbook-theme-navy").textContent = "Dark";

// Versions: each build lives in its own folder (main/, 0.2/, 0.1/) next to a versions.json
// that lists them, newest first, e.g. ["main", "0.2", "0.1"]. Without that file (a local
// `mdbook serve`), nothing below shows up.
(async () => {
  const bookRoot = new URL(path_to_root || "./", location.href);
  const siteRoot = new URL("../", bookRoot);
  let versions;
  try {
    const res = await fetch(new URL("versions.json", siteRoot));
    if (!res.ok) return;
    versions = await res.json();
  } catch {
    return;
  }
  const current = bookRoot.pathname.split("/").filter(Boolean).pop();
  if (!versions.includes(current)) return;
  const page = location.pathname.slice(bookRoot.pathname.length);
  const latest = versions.find(v => v !== "main");

  // Dropdown in the menu bar: opens the same page in the chosen version, or that
  // version's first page when the page does not exist there.
  const select = document.createElement("select");
  select.id = "newt-version";
  select.setAttribute("aria-label", "Documentation version");
  select.innerHTML = versions.map(v => `<option value="${v}">${v === "main" ? "main (unreleased)" : v}</option>`).join("");
  select.value = current;
  select.onchange = async () => {
    const target = new URL(`${select.value}/${page}`, siteRoot);
    const found = await fetch(target, {method: "HEAD"}).then(r => r.ok, () => false);
    location.href = found ? target : new URL(`${select.value}/`, siteRoot);
  };
  document.querySelector("#mdbook-menu-bar .right-buttons").prepend(select);

  // Banner on anything that is not the latest release.
  if (!latest || current === latest) return;
  const banner = document.createElement("p");
  banner.className = "newt-version-banner";
  const link = `<a href="${new URL(`${latest}/`, siteRoot)}">${latest}</a>`;
  banner.innerHTML = current === "main"
    ? `You are reading the docs for unreleased changes on <code>main</code>. The latest release is ${link}.`
    : `You are reading the docs for ${current}. The latest release is ${link}.`;
  document.querySelector("#mdbook-content main").prepend(banner);
})();
