
import { useState } from "react";

export default function SignLookup({
  apiBaseUrl = "http://127.0.0.1:8001"
}) {
  const [text, setText] = useState("");
  const [videos, setVideos] = useState([]);
  const [analysis, setAnalysis] = useState(null);
  const [status, setStatus] = useState("");
  const [message, setMessage] = useState("");
  const [loading, setLoading] = useState(false);

  const handleLookup = async () => {
    if (!text.trim()) {
      setMessage("يرجى كتابة النص العربي أولاً.");
      setVideos([]);
      setAnalysis(null);
      return;
    }

    setLoading(true);
    setMessage("");
    setVideos([]);
    setAnalysis(null);

    try {
      const baseUrl = apiBaseUrl.replace(/\/+$/, "");

      const response = await fetch(
        `${baseUrl}/api/sign/lookup`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({ text: text.trim() }),
        }
      );

      if (!response.ok) {
        throw new Error(`Request failed: ${response.status}`);
      }

      const data = await response.json();

      setStatus(data.status);
      setVideos(data.videos || []);
      setAnalysis(data.analysis || null);

      if (data.videos?.length > 0) {
        setMessage("تم تحليل الجملة والعثور على الإشارات.");
      } else {
        setMessage("لم يتم العثور على فيديوهات لهذه الجملة.");
      }

    } catch (error) {
      console.error("Sign lookup error:", error);
      setMessage("تعذر الاتصال بالخادم. تأكد من تشغيل Backend.");
    } finally {
      setLoading(false);
    }
  };

  const cardStyle = {
    background: "#ffffff",
    border: "1px solid #e5e7eb",
    borderRadius: "10px",
    padding: "15px",
    textAlign: "center",
  };

  return (
    <section
      dir="rtl"
      style={{
        maxWidth: "850px",
        margin: "20px auto",
        color: "#222",
        padding: "10px",
      }}
    >
      <h2>تحويل النص إلى إشارات</h2>

      <label htmlFor="sign-text">
        أدخل الجملة باللغة العربية:
      </label>

      <textarea
        id="sign-text"
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="مثلاً: أريد تناول المثلجات"
        rows={3}
        style={{
          display: "block",
          width: "100%",
          margin: "10px 0",
          padding: "12px",
          boxSizing: "border-box",
          borderRadius: "8px",
          border: "1px solid #ccc",
          fontSize: "16px",
        }}
      />

      <button
        onClick={handleLookup}
        disabled={loading}
        style={{ padding: "10px 25px", cursor: "pointer" }}
      >
        {loading ? "جاري التحليل..." : "تحليل وعرض الإشارات"}
      </button>

      {message && <p role="status">{message}</p>}

      {/* Sentence Analysis */}
      {analysis && (
        <section style={{ marginTop: "25px" }}>
          <h3>تحليل الجملة</h3>

          <div
            style={{
              display: "grid",
              gridTemplateColumns: "repeat(auto-fit, minmax(140px, 1fr))",
              gap: "10px",
            }}
          >
            <div style={cardStyle}>
              <h2>{analysis.total_words}</h2>
              <p>إجمالي الكلمات</p>
            </div>

            <div style={cardStyle}>
              <h2 style={{ color: "#16834b" }}>
                {analysis.recognized_words_with_video_count}
              </h2>
              <p>كلمات تم التعرف عليها ولها فيديو</p>
            </div>

            <div style={cardStyle}>
              <h2 style={{ color: "#c47b13" }}>
                {analysis.recognized_words_without_video_count}
              </h2>
              <p>كلمات معروفة بدون فيديو</p>
            </div>

            <div style={cardStyle}>
              <h2 style={{ color: "#c0392b" }}>
                {analysis.unrecognized_words_count}
              </h2>
              <p>كلمات غير متعرف عليها</p>
            </div>

            <div style={cardStyle}>
              <h2>{analysis.ignored_words_count}</h2>
              <p>كلمات مساعدة تم استبعادها</p>
            </div>

            <div style={cardStyle}>
              <h2 style={{ color: "#16834b" }}>
                {analysis.available_videos_count}
              </h2>
              <p>إشارات لها فيديو متوفر</p>
            </div>
          </div>

          {/* Coverage */}
          <div
            style={{
              ...cardStyle,
              marginTop: "12px",
              textAlign: "right",
            }}
          >
            <h4>نسبة التعرف على كلمات المحتوى</h4>
            <strong>
              {analysis.recognition_coverage_percent}%
            </strong>

            <h4>نسبة تغطية الفيديوهات</h4>
            <strong>
              {analysis.video_coverage_percent}%
            </strong>
          </div>

          {/* Phrase Analysis */}
          <h3 style={{ marginTop: "25px" }}>
            العبارات التي تم التعرف عليها ومعانيها
          </h3>

          {analysis.recognized_phrases?.length > 0 ? (
            analysis.recognized_phrases.map((phrase, index) => (
              <div
                key={`${phrase.sign_id}-${index}`}
                style={{
                  ...cardStyle,
                  textAlign: "right",
                  marginBottom: "10px",
                }}
              >
                <h4>{phrase.matched_text}</h4>

                <p>
                  <strong>المعنى:</strong>{" "}
                  {phrase.meaning || "غير محدد"}
                </p>

                <p>
                  <strong>Sign ID:</strong> {phrase.sign_id}
                </p>

                <p>
                  <strong>طريقة التعرف:</strong>{" "}
                  {phrase.match_type === "exact"
                    ? "Exact Matching"
                    : "Semantic Search"}
                </p>

                {phrase.matched_dictionary_phrase && (
                  <p>
                    <strong>العبارة المقابلة في القاموس:</strong>{" "}
                    {phrase.matched_dictionary_phrase}
                  </p>
                )}

                {phrase.similarity !== null &&
                  phrase.similarity !== undefined && (
                    <p>
                      <strong>Similarity:</strong>{" "}
                      {phrase.similarity}
                    </p>
                  )}

                <p>
                  <strong>الفيديو:</strong>{" "}
                  {phrase.video_available ? "متوفر" : "غير متوفر"}
                </p>
              </div>
            ))
          ) : (
            <p>لم يتم التعرف على أي عبارات.</p>
          )}

          {/* Unrecognized Words */}
          {analysis.unrecognized_words?.length > 0 && (
            <div style={{ marginTop: "20px" }}>
              <h3>الكلمات التي لم يتعرف عليها النظام</h3>
              <p style={{ color: "#c0392b" }}>
                {analysis.unrecognized_words.join("، ")}
              </p>
            </div>
          )}

          {analysis.ignored_words?.length > 0 && (
            <div style={{ marginTop: "15px" }}>
              <h4>الكلمات المساعدة المستبعدة</h4>
              <p>{analysis.ignored_words.join("، ")}</p>
            </div>
          )}
        </section>
      )}

      {/* Video Results */}
      {videos.length > 0 && (
        <section style={{ marginTop: "30px" }}>
          <h3>فيديوهات الإشارات</h3>

          {videos.map((video, index) => (
            <div
              key={`${video.sign_id}-${index}`}
              style={{
                ...cardStyle,
                marginBottom: "20px",
              }}
            >
              <h4>
                {index + 1}. {video.sign_id}
              </h4>

              <video
                src={video.url}
                controls
                preload="metadata"
                style={{
                  width: "100%",
                  maxWidth: "500px",
                }}
              >
                متصفحك لا يدعم تشغيل الفيديو.
              </video>
            </div>
          ))}
        </section>
      )}

      {status === "partial" && (
        <p>تم التعرف على بعض أجزاء الجملة فقط.</p>
      )}
    </section>
  );
}
