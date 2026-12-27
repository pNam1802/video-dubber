// Trang YouTube không được gọi thẳng máy chủ Nora (CSP/CORS), nên mọi request đi qua đây,
// kèm cookie đăng nhập Nora của trình duyệt này.
const SERVER = chrome.runtime.getManifest().host_permissions[0].replace("/*", "");

chrome.runtime.onMessage.addListener(function (msg, _sender, reply) {
  (async function () {
    if (msg.login) {
      await chrome.tabs.create({ url: SERVER + "/login" });
      return {};
    }
    if (msg.permission) {
      await chrome.tabs.create({ url: "chrome://extensions/?id=" + chrome.runtime.id });
      return {};
    }
    const options = { headers: { "X-Nora": "1" }, credentials: "include", cache: "no-store" };
    if (msg.body) {
      options.method = "POST";
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(msg.body);
    }
    try {
      const res = await fetch(SERVER + msg.path, options);
      if (res.status === 401) return { login: true, error: "Hãy đăng nhập Nora rồi bấm lại." };
      const data = await res.json();
      return res.ok ? data : { error: data.error || "Máy chủ Nora đang lỗi (" + res.status + ")." };
    } catch (err) {
      // Người dùng chỉ cho tiện ích chạy trên YouTube: Chrome chặn request, trông y như mất mạng.
      if (!(await chrome.permissions.contains({ origins: [SERVER + "/*"] }))) {
        return { blocked: true, error: "Trình duyệt chưa cho tiện ích truy cập máy chủ Nora. Bấm nút bên dưới, " +
          "ở mục Quyền truy cập trang web hãy bật " + new URL(SERVER).host + ", rồi bấm Nghe tiếng Việt lại." };
      }
      return { offline: true, error: "Không kết nối được máy chủ Nora, hãy thử lại." };
    }
  })().then(reply);
  return true; // trả lời sau
});
