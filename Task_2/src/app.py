import streamlit as st
import json
import pickle
import yaml
import time
import subprocess
import random
from pathlib import Path
import matplotlib.pyplot as plt
import torch
import sys

# Set path resolution from src directory
sys.path.append(str(Path(__file__).resolve().parent))

from utils import load_config, resolve_path, get_device
from dataset import load_processed
import generate
import collect_data
import preprocess

# Page configuration for a professional wide layout
st.set_page_config(
    page_title="AI Music Composer — Bach Chorale Generator",
    page_icon="🎹",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom css for high-end styling
st.markdown("""
<style>
    .reportview-container {
        background: #11111b;
    }
    .stMetric {
        background: #1e1e2e;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #313244;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        font-weight: bold;
    }
    .stProgress > div > div > div > div {
        background-color: #cba6f7;
    }
</style>
""", unsafe_allow_html=True)

# 1. Load Configurations
cfg = load_config("config.yaml")

# 2. Cache Model Loading for instant generation
@st.cache_resource
def load_cached_model(checkpoint_path, _cfg_data):
    device = get_device()
    try:
        model, token_to_id, id_to_token = generate.load_model_and_vocab(_cfg_data, checkpoint_path, device)
        return model, token_to_id, id_to_token, device
    except Exception as e:
        return None, None, None, str(e)

# Helper to check background process state
def check_train_status():
    if "train_status" not in st.session_state:
        st.session_state["train_status"] = "idle"
        
    if "train_proc" in st.session_state:
        proc = st.session_state["train_proc"]
        poll = proc.poll()
        if poll is None:
            st.session_state["train_status"] = "running"
        elif poll == 0:
            st.session_state["train_status"] = "completed"
        else:
            st.session_state["train_status"] = "failed"
            
    return st.session_state["train_status"]

# Header
st.title("🎹 AI Music Composer Dashboard")
st.markdown("An end-to-end deep learning pipeline to generate four-part Baroque chorales using a stacked LSTM model.")

st.divider()

# Status Badges
raw_dir = resolve_path(cfg["data"]["raw_midi_dir"])
raw_ok = len(list(raw_dir.glob("*.mid"))) >= cfg["data"]["min_pieces"] if raw_dir.exists() else False

processed_dir = resolve_path(cfg["data"]["processed_dir"])
vocab_path = processed_dir / "vocab.json"
pieces_path = processed_dir / "encoded_pieces.pkl"
prep_ok = vocab_path.exists() and pieces_path.exists()

checkpoint_dir = resolve_path(cfg["train"]["checkpoint_dir"])
checkpoint_path = checkpoint_dir / "best_model.pt"
model_ok = checkpoint_path.exists()

col1, col2, col3 = st.columns(3)
with col1:
    st.metric(
        label="Step 1: MIDI Dataset",
        value="Ready" if raw_ok else "Missing",
        delta=f"{len(list(raw_dir.glob('*.mid')))} files" if raw_ok else "No files collected yet",
        delta_color="normal" if raw_ok else "inverse"
    )
with col2:
    st.metric(
        label="Step 2: Tokenized Vocab",
        value="Ready" if prep_ok else "Missing",
        delta="Preprocessed" if prep_ok else "Run preprocess step",
        delta_color="normal" if prep_ok else "inverse"
    )
with col3:
    st.metric(
        label="Step 3: LSTM Model",
        value="Trained" if model_ok else "Untrained",
        delta="best_model.pt found" if model_ok else "Run model training",
        delta_color="normal" if model_ok else "inverse"
    )

st.divider()

# Sidebar: Environment Info
with st.sidebar:
    st.header("⚙️ System Status")
    st.info(f"**Compute Device:** {get_device().type.upper()}")
    
    # Vocabulary Info
    if prep_ok:
        with open(vocab_path, "r") as f:
            vocab = json.load(f)
        st.success(f"**Vocab Size:** {len(vocab['token_to_id'])} tokens")
    else:
        st.warning("Vocab not yet built.")
        
    # Checkpoint Info
    if model_ok:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        st.success(f"**Best Model Epoch:** {checkpoint.get('epoch', 'N/A')}\n\n**Best Val Loss:** {checkpoint.get('val_loss', 0.0):.4f}")
    else:
        st.warning("Model checkpoint not found.")

# Tabs
tab1, tab2, tab3 = st.tabs(["📥 Data Pipeline", "🧠 Model Training", "🎵 Composer & Visualizer"])

# TAB 1: DATA PIPELINE
with tab1:
    st.header("1. MIDI Collection & Representation")
    st.markdown("""
    Bach's 4-part chorales (soprano/alto/tenor/bass) are harmony-rich structures.
    * **Key Transposition:** To simplify sequence learning, every chorale is transposed to a common key (C major/A minor).
    * **Chordification & Fused Representation:** We collapse the 4 independent voices into a single vertical sequence of chords, tokenizing each chord by pitch content and duration (e.g. `60.64.67.72_1.0`).
    * **Rare Token Collapsing:** Any voicing seen fewer than 5 times is merged into `<RARE>_<duration>` to keep vocabulary search spaces tractable.
    """)
    
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Action: Collect & Transpose MIDI")
        st.markdown("Download and transpose J.S. Bach's chorale corpus directly from `music21`'s built-in database.")
        if st.button("Collect MIDI Corpus"):
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            try:
                for current, total, msg in collect_data.collect_generator(cfg):
                    progress_bar.progress(current / total)
                    status_text.text(f"Progress: {current}/{total} - {msg}")
                st.success("Successfully collected all MIDI files!")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"Error collecting data: {str(e)}")

    with col_right:
        st.subheader("Action: Preprocess Note Sequences")
        st.markdown("Parse MIDI, chordify note slices, and output token vocabularies.")
        if st.button("Run Tokenization Preprocessing"):
            if not raw_ok:
                st.error("Please run step 1 (Collect MIDI) first.")
            else:
                progress_bar = st.progress(0.0)
                status_text = st.empty()
                try:
                    stats = None
                    for current, total, info in preprocess.run_generator(cfg):
                        if isinstance(info, dict):
                            stats = info
                        else:
                            progress_bar.progress(current / total)
                            status_text.text(f"Progress: {current}/{total} - {info}")
                    st.success("Preprocessing completed!")
                    if stats:
                        st.json(stats)
                    time.sleep(1.5)
                    st.rerun()
                except Exception as e:
                    st.error(f"Error during preprocessing: {str(e)}")


# TAB 2: MODEL TRAINING
with tab2:
    st.header("2. LSTM Model Training Dashboard")
    st.markdown("""
    The generative model is a stacked LSTM (stacked recurrent layers).
    It takes a context window of tokens (default 32) and predicts a categorical distribution (softmax) over the vocabulary for the next chord token.
    """)
    
    if not prep_ok:
        st.warning("⚠️ Preprocessing must be completed before training can start.")
    else:
        # Hyperparameters
        col_hp1, col_hp2, col_hp3, col_hp4 = st.columns(4)
        with col_hp1:
            epochs = st.number_input("Epochs", min_value=1, max_value=200, value=int(cfg["train"]["epochs"]))
        with col_hp2:
            batch_size = st.number_input("Batch Size", min_value=16, max_value=256, value=int(cfg["train"]["batch_size"]), step=16)
        with col_hp3:
            lr = st.number_input("Learning Rate", min_value=0.0001, max_value=0.1, value=float(cfg["train"]["learning_rate"]), format="%.4f")
        with col_hp4:
            patience = st.number_input("Early Stop Patience", min_value=1, max_value=30, value=int(cfg["train"]["early_stop_patience"]))
            
        status = check_train_status()
        
        if status == "running":
            st.info("⚡ Training is currently running in the background...")
            
            # Read progress file
            progress_file = resolve_path("outputs/training_progress.json")
            if progress_file.exists():
                try:
                    with open(progress_file, "r") as f:
                        prog = json.load(f)
                    
                    cur_epoch = prog["current_epoch"]
                    tot_epochs = prog["total_epochs"]
                    st.progress(cur_epoch / tot_epochs, text=f"Epoch {cur_epoch}/{tot_epochs}")
                    
                    # Live Plot
                    train_loss = prog["train_loss"]
                    val_loss = prog["val_loss"]
                    if train_loss:
                        fig, ax = plt.subplots(figsize=(10, 4))
                        ax.plot(train_loss, label="Train Loss", color="#cba6f7", linewidth=2)
                        ax.plot(val_loss, label="Validation Loss", color="#89b4fa", linewidth=2)
                        ax.set_xlabel("Epoch")
                        ax.set_ylabel("Cross-Entropy Loss")
                        ax.set_title("Real-Time Training Performance")
                        ax.legend()
                        ax.grid(alpha=0.3)
                        st.pyplot(fig)
                        plt.close(fig)
                except Exception:
                    pass
            
            # Display real-time console logs
            st.subheader("📋 Training Console Logs")
            log_file_path = resolve_path("outputs/train.log")
            if log_file_path.exists():
                try:
                    with open(log_file_path, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                    st.code("".join(lines[-15:]))
                except Exception:
                    pass

            if st.button("Stop Training"):
                if "train_proc" in st.session_state:
                    st.session_state["train_proc"].kill()
                    del st.session_state["train_proc"]
                st.session_state["train_status"] = "idle"
                st.warning("Training stopped by user.")
                time.sleep(1)
                st.rerun()
                
            # Autorefresh to poll status
            time.sleep(1.5)
            st.rerun()
            
        elif status == "completed":
            st.success("🎉 Background training process finished successfully!")
            
            # Show final plot
            progress_file = resolve_path("outputs/training_progress.json")
            if progress_file.exists():
                try:
                    with open(progress_file, "r") as f:
                        prog = json.load(f)
                    train_loss = prog["train_loss"]
                    val_loss = prog["val_loss"]
                    if train_loss:
                        fig, ax = plt.subplots(figsize=(10, 4))
                        ax.plot(train_loss, label="Train Loss", color="#cba6f7", linewidth=2)
                        ax.plot(val_loss, label="Validation Loss", color="#89b4fa", linewidth=2)
                        ax.set_xlabel("Epoch")
                        ax.set_ylabel("Cross-Entropy Loss")
                        ax.set_title("Final Training Performance")
                        ax.legend()
                        ax.grid(alpha=0.3)
                        st.pyplot(fig)
                        plt.close(fig)
                except Exception:
                    pass
            
            if st.button("Dismiss & Start New Training"):
                if "train_proc" in st.session_state:
                    del st.session_state["train_proc"]
                st.session_state["train_status"] = "idle"
                st.rerun()
                
        elif status == "failed":
            st.error("❌ Background training process failed. Check the console logs below.")
            
            # Show logs to help troubleshoot
            log_file_path = resolve_path("outputs/train.log")
            if log_file_path.exists():
                try:
                    with open(log_file_path, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                    st.code("".join(lines[-25:]))
                except Exception:
                    pass
                    
            if st.button("Dismiss & Try Again"):
                if "train_proc" in st.session_state:
                    del st.session_state["train_proc"]
                st.session_state["train_status"] = "idle"
                st.rerun()
                
        else: # idle
            if st.button("Start Background Training"):
                # Save temp configuration with overridden values
                temp_cfg = cfg.copy()
                temp_cfg["train"]["epochs"] = epochs
                temp_cfg["train"]["batch_size"] = batch_size
                temp_cfg["train"]["learning_rate"] = lr
                temp_cfg["train"]["early_stop_patience"] = patience
                
                temp_config_path = resolve_path("outputs/temp_config.yaml")
                temp_config_path.parent.mkdir(parents=True, exist_ok=True)
                with open(temp_config_path, "w") as f:
                    yaml.safe_dump(temp_cfg, f)
                
                # Launch train.py in background, redirecting stdout/stderr to a file to prevent pipe buffer deadlock
                log_file_path = resolve_path("outputs/train.log")
                log_file_path.parent.mkdir(parents=True, exist_ok=True)
                log_file = open(log_file_path, "w", encoding="utf-8")
                
                cmd = ["python", "src/train.py", "--config", "outputs/temp_config.yaml"]
                proc = subprocess.Popen(cmd, stdout=log_file, stderr=log_file, text=True)
                st.session_state["train_proc"] = proc
                st.session_state["train_status"] = "running"
                st.rerun()

# TAB 3: COMPOSER & VISUALIZER
with tab3:
    st.header("3. Autoregressive Music Composition")
    st.markdown("""
    Given a seed sequence from the Bach chorale corpus, the LSTM predicts the next chord slice.
    Adjust the options below to compose a unique Baroque piece.
    """)
    
    if not model_ok:
        st.warning("⚠️ You must train the LSTM model before generating music. Check the model status in Sidebar.")
    else:
        # Load preprocessed pieces for seeding selection
        pieces, files = load_processed(cfg["data"]["processed_dir"])
        
        col_gen1, col_gen2, col_gen3 = st.columns(3)
        with col_gen1:
            gen_len = st.slider("Composition Length (tokens)", 50, 400, int(cfg["generate"]["default_length"]))
            temperature = st.slider("Temperature (randomness/creativity)", 0.2, 2.0, float(cfg["generate"]["temperature"]), step=0.05)
        with col_gen2:
            top_k = st.slider("Top-K (candidate filtering)", 1, 50, int(cfg["generate"]["top_k"]))
            seed_file = st.selectbox("Seed Piece Source", files)
        with col_gen3:
            gen_seed = st.number_input("RNG Generation Seed", value=42)
            
        # Initialize session state for persistent generation output
        if "generated_tokens" not in st.session_state:
            st.session_state["generated_tokens"] = None
            st.session_state["midi_data"] = None

        if st.button("Compose Bach Piece 🎼"):
            with st.spinner("Model is composing chord-by-chord..."):
                # Load cache model
                model, token_to_id, id_to_token, dev_or_err = load_cached_model(str(checkpoint_path), cfg)
                
                if model is None:
                    st.error(f"Failed to load model: {dev_or_err}")
                else:
                    # Retrieve the seed segment
                    file_idx = files.index(seed_file)
                    selected_piece = pieces[file_idx]
                    
                    random.seed(gen_seed)
                    seq_len = cfg["data"]["sequence_length"]
                    start_idx = random.randint(0, max(0, len(selected_piece) - seq_len))
                    seed_tokens = selected_piece[start_idx:start_idx + seq_len]
                    
                    # Generate
                    generated_ids = generate.generate_tokens(model, seed_tokens, gen_len, temperature, top_k, dev_or_err)
                    generated_str_tokens = [id_to_token[i] for i in generated_ids]
                    
                    # Save midi
                    out_dir = resolve_path(cfg["generate"]["output_dir"])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    midi_path = out_dir / "generated_piece.mid"
                    generate.tokens_to_midi(generated_str_tokens, midi_path)
                    
                    # Store in session state to prevent vanishing when downloading
                    with open(midi_path, "rb") as f:
                        midi_bytes = f.read()
                    
                    st.session_state["generated_tokens"] = generated_str_tokens
                    st.session_state["midi_data"] = midi_bytes
                    st.success("Successfully generated piece!")

        # Render generated results persistently outside the button trigger
        if st.session_state["generated_tokens"] is not None:
            generated_str_tokens = st.session_state["generated_tokens"]
            midi_bytes = st.session_state["midi_data"]
            
            # Plot Piano Roll
            st.subheader("🎹 Visual Piano Roll")
            fig, ax = plt.subplots(figsize=(10, 4.5))
            current_time = 0.0
            
            for tok in generated_str_tokens:
                pitch_part, dur_part = tok.rsplit("_", 1)
                d = float(dur_part)
                if pitch_part not in ("R", "<RARE>"):
                    try:
                        pitches = [int(p) for p in pitch_part.split(".")]
                        for p in pitches:
                            # Plot rectangular note blocks
                            ax.barh(p, d, left=current_time, height=0.8, color="#a6e3a1", edgecolor="#11111b", align='center')
                    except Exception:
                        pass
                current_time += d
            
            ax.set_xlabel("Time (quarter notes / beats)", color="white")
            ax.set_ylabel("MIDI Pitch (Notes)", color="white")
            ax.tick_params(colors="white")
            ax.grid(alpha=0.2)
            fig.patch.set_facecolor('#1e1e2e')
            ax.set_facecolor('#11111b')
            st.pyplot(fig)
            plt.close(fig)
            
            # Play Audio & Download
            audio_col1, audio_col2 = st.columns(2)
            with audio_col1:
                st.subheader("🔊 Listen")
                # Custom built-in Web Audio API synthesizer player
                import streamlit.components.v1 as components
                tokens_json = json.dumps(generated_str_tokens)
                
                html_code = f"""
                <!DOCTYPE html>
                <html>
                <head>
                    <style>
                        .player-container {{
                            background: #1e1e2e;
                            border: 1px solid #313244;
                            border-radius: 12px;
                            padding: 20px;
                            text-align: center;
                            font-family: system-ui, sans-serif;
                            color: #cdd6f4;
                        }}
                        .btn {{
                            background: #cba6f7;
                            border: none;
                            color: #11111b;
                            padding: 12px 24px;
                            margin: 6px;
                            font-weight: bold;
                            font-size: 14px;
                            border-radius: 8px;
                            cursor: pointer;
                            transition: background 0.2s, transform 0.1s;
                        }}
                        .btn:hover {{
                            background: #b4befe;
                        }}
                        .btn:active {{
                            transform: scale(0.96);
                        }}
                        .status {{
                            margin-top: 10px;
                            font-size: 14px;
                            color: #a6e3a1;
                            font-weight: bold;
                        }}
                    </style>
                </head>
                <body>
                    <div class="player-container">
                        <button class="btn" id="playBtn">Play 🔊</button>
                        <button class="btn" id="stopBtn">Stop ⏹️</button>
                        <div class="status" id="statusText">Status: Ready</div>
                    </div>
                    
                    <script>
                        const tokens = {tokens_json};
                        let audioCtx = null;
                        let activeNodes = [];
                        let playTimeout = null;
                        let isPlaying = false;
                        
                        document.getElementById('playBtn').addEventListener('click', () => {{
                            if (isPlaying) stop();
                            play();
                        }});
                        
                        document.getElementById('stopBtn').addEventListener('click', () => {{
                            stop();
                        }});
                        
                        function play() {{
                            isPlaying = true;
                            document.getElementById('statusText').innerText = "Status: Playing...";
                            audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                            
                            let tempo = 120;
                            let beatDuration = 60 / tempo;
                            let time = audioCtx.currentTime + 0.1;
                            
                            let totalDuration = 0;
                            
                            tokens.forEach(tok => {{
                                let parts = tok.split('_');
                                let pitchesStr = parts[0];
                                let durStr = parts[1];
                                let duration = parseFloat(durStr) * beatDuration;
                                
                                if (pitchesStr !== 'R' && pitchesStr !== '<RARE>') {{
                                    let pitches = pitchesStr.split('.').map(Number);
                                    pitches.forEach(midi => {{
                                        let freq = 440 * Math.pow(2, (midi - 69) / 12);
                                        
                                        let osc = audioCtx.createOscillator();
                                        let gain = audioCtx.createGain();
                                        
                                        // Timbre design: triangle wave (pipe organ sound)
                                        osc.type = 'triangle';
                                        osc.frequency.setValueAtTime(freq, time);
                                        
                                        gain.gain.setValueAtTime(0, time);
                                        gain.gain.linearRampToValueAtTime(0.12, time + 0.05); // Attack
                                        gain.gain.exponentialRampToValueAtTime(0.001, time + duration); // Decay/Release
                                        
                                        osc.connect(gain);
                                        gain.connect(audioCtx.destination);
                                        
                                        osc.start(time);
                                        osc.stop(time + duration);
                                        
                                        activeNodes.push(osc);
                                    }});
                                }}
                                time += duration;
                                totalDuration += duration;
                            }});
                            
                            playTimeout = setTimeout(() => {{
                                document.getElementById('statusText').innerText = "Status: Finished";
                                isPlaying = false;
                            }}, totalDuration * 1000 + 200);
                        }}
                        
                        function stop() {{
                            if (playTimeout) clearTimeout(playTimeout);
                            activeNodes.forEach(node => {{
                                try {{ node.stop(); }} catch(e) {{}}
                            }});
                            activeNodes = [];
                            if (audioCtx) {{
                                audioCtx.close();
                                audioCtx = null;
                            }}
                            document.getElementById('statusText').innerText = "Status: Stopped";
                            isPlaying = false;
                        }}
                    </script>
                </body>
                </html>
                """
                components.html(html_code, height=130)
                
            with audio_col2:
                st.subheader("💾 Download")
                st.download_button(
                    label="Download MIDI File",
                    data=midi_bytes,
                    file_name="generated_piece.mid",
                    mime="audio/midi"
                )

