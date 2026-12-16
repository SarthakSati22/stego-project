import { useState } from "react";
import AudioStego from "./AudioStego.jsx";
import AudioVideoStego from "./AudioVideoStego.jsx";
import PhotoStego from "./PhotoStego.jsx";
import ThreeCarrier from "./ThreeCarrier.jsx";
import VideoStego from "./VideoStego.jsx";
import { IconShield } from "./components/Icons.jsx";
import "./App.css";

const TABS = [
  { id: "photo", label: "Image Steganography" },
  { id: "audio", label: "Audio Steganography" },
  { id: "video", label: "Video Steganography" },
  { id: "av", label: "Audio & Video" },
  { id: "tri", label: "Main Workbench" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("photo");

  return (
    <div>
      <header className="site-header">
        <div className="header-inner">
          <div className="header-top">
            <div className="brand">
              <div className="brand-mark">
                <IconShield size={19} />
              </div>
              <div className="brand-text">
                <h1 className="brand-title">CipherVeil</h1>
                <span className="brand-sub">Cross-Modal Cryptographic Steganography</span>
              </div>
            </div>
          </div>

          <nav className="nav-tabs" role="tablist">
            {TABS.map((tab) => (
              <button
                key={tab.id}
                role="tab"
                aria-selected={activeTab === tab.id}
                className={`nav-tab ${activeTab === tab.id ? "active" : ""}`}
                onClick={() => setActiveTab(tab.id)}
              >
                {tab.label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className={`main-container ${activeTab !== "tri" ? "narrow" : ""}`}>
        {activeTab === "photo" && <PhotoStego />}
        {activeTab === "audio" && <AudioStego />}
        {activeTab === "video" && <VideoStego />}
        {activeTab === "av" && <AudioVideoStego />}
        {activeTab === "tri" && <ThreeCarrier />}
      </main>
    </div>
  );
}
