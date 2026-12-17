(() => {
  const picker = document.querySelector(".entry-picker");
  const input = picker.querySelector("input");
  const status = picker.querySelector('[role="status"]');
  const root = document.getElementById("root");
  let pending = false;

  function start(files) {
    if (pending) return;
    pending = true;
    input.disabled = true;
    status.textContent = `Đang mở ${files.length} ảnh…`;

    function showRuntime() {
      observer.disconnect();
      clearTimeout(timeout);
      picker.hidden = true;
      document.getElementById("leaf-page").removeAttribute("role");
      root.classList.add("active");
    }
    function handOff() {
      const widget = root.querySelector('.st-key-entry_upload input[type="file"]');
      if (!widget || widget.disabled) return;
      showRuntime();
      // The native uploader retains its normal change handler, validation
      // and session ownership, whether the files came from the dialog or a drop.
      try {
        const transfer = new DataTransfer();
        for (const file of files) transfer.items.add(file);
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

  input.addEventListener("change", () => {
    if (input.files.length) start(Array.from(input.files));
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
    if (event.dataTransfer.files.length) start(Array.from(event.dataTransfer.files));
  });
})();
