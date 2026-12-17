import SignLookup from "./SignLookup";

function App() {
  return (
    <main
      style={{
        minHeight: "100vh",
        padding: "30px 20px",
        backgroundColor: "#f5f6fa",
        fontFamily: "Arial, sans-serif",
      }}
    >
      <SignLookup apiBaseUrl="http://127.0.0.1:8001" />
    </main>
  );
}

export default App;