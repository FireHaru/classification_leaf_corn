(() => {
  const picker = document.querySelector(".entry-picker");
  const input = picker.querySelector("input");
  const sample = picker.querySelector("button");
  const status = picker.querySelector('[role="status"]');
  const root = document.getElementById("root");
  let pending = false;

  function start(file) {
    if (pending) return;
    pending = true;
    sample.disabled = input.disabled = true;
    status.textContent = file ? "Đang mở ảnh…" : "Đang mở ảnh mẫu…";

    function showRuntime() {
      observer.disconnect();
      clearTimeout(timeout);
      picker.hidden = true;
      document.getElementById("leaf-page").removeAttribute("role");
      root.classList.add("active");
    }
    function handOff() {
      const widget = root.querySelector('.st-key-entry_upload input[type="file"]');
      const example = root.querySelector(".st-key-sample_preview button");
      if (!widget || !example || example.disabled) return;
      showRuntime();
      if (!file) {
        example.click();
        return;
      }
      // The native uploader retains its normal change handler, validation
      // and session ownership, whether the file came from the dialog or a drop.
      try {
        const transfer = new DataTransfer();
        transfer.items.add(file);
        widget.files = transfer.files;
        widget.dispatchEvent(new Event("change", { bubbles: true }));
      } catch {
        // The picker is available directly if the browser cannot pass files.
        widget.focus();
      }
    }
    const observer = new MutationObserver(handOff);
    observer.observe(root, {childList: true, subtree: true, attributes: true, attributeFilter: ["disabled"]});
    const timeout = setTimeout(reportFailure, 30000);
    function reportFailure() {
      observer.disconnect();
      clearTimeout(timeout);
      status.textContent = "Chưa mở được công cụ. ";
      const retry = document.createElement("a");
      retry.href = location.href;
      retry.textContent = "Tải lại trang";
      status.append(retry);
    }
    const assets = document.getElementById("runtime-assets").content;
    for (const link of assets.querySelectorAll("link")) {
      document.head.append(link.cloneNode(true));
    }
    const runtime = document.createElement("script");
    runtime.type = "module";
    runtime.src = assets.querySelector('script[type="module"]').getAttribute("src");
    runtime.onerror = reportFailure;
    document.head.append(runtime);
  }

  sample.addEventListener("click", () => start(null));
  input.addEventListener("change", () => {
    if (input.files.length) start(input.files[0]);
  });
  for (const name of ["dragenter", "dragover"]) {
    picker.addEventListener(name, event => {
      event.preventDefault();
      picker.classList.add("dragging");
    });
  }
  picker.addEventListener("dragleave", event => {
    if (!picker.contains(event.relatedTarget)) picker.classList.remove("dragging");
  });
  picker.addEventListener("drop", event => {
    event.preventDefault();
    picker.classList.remove("dragging");
    if (event.dataTransfer.files.length) start(event.dataTransfer.files[0]);
  });
})();
