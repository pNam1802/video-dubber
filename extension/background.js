// Trang YouTube không được gọi thẳng máy chủ Nora (CSP/CORS), nên mọi request đi qua đây.
const SERVER = "http://127.0.0.1:5055";

chrome.runtime.onMessage.addListener(function (msg, _sender, reply) {
  (async function () {
    const options = { headers: { "X-Nora": "1" } };
    if (msg.body) {
      options.method = "POST";
      options.headers["Content-Type"] = "application/json";
      options.body = JSON.stringify(msg.body);
    }
    let res;
    try {
      res = await fetch(SERVER + msg.path, options);
    } catch (err) {
      return { error: "Chưa bật máy chủ Nora trên máy này." };
    }
    if (msg.audio && res.ok) {
      const bytes = new Uint8Array(await res.arrayBuffer());
      let text = "";
      for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
      return { base64: btoa(text) };
    }
    return res.json().catch(function () { return { error: "Máy chủ Nora trả lời lỗi (" + res.status + ")." }; });
  })().then(reply);
  return true; // trả lời sau
});
