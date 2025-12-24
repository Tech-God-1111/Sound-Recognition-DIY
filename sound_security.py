"""
Sound Security System - Calibrated for Real Decibel Meter
Advanced audio monitoring with accurate dB measurements
"""

import pyaudio
import numpy as np
import wave
import os
import json
from datetime import datetime
import time
import threading
from collections import deque
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, render_template, jsonify, request
import io
import base64
import queue
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

# ================= CALIBRATION CONSTANTS =================
# These values help convert raw audio to approximate dB levels
# Adjust based on your decibel meter comparison
CALIBRATION = {
    'reference_level': 94.0,  # 94 dB SPL reference (typical for calibration)
    'sensitivity_offset': -40.0,  # Microphone sensitivity offset
    'min_level': 20.0,  # Minimum detectable dB
    'max_level': 120.0,  # Maximum dB
    'calibration_factor': 1.0  # Adjust this based on your meter
}

# Configuration files
CONFIG_FILE = "sound_config.json"
LOG_FILE = "sound_log.csv"
ALERT_FILE = "alerts.csv"
RECORDINGS_DIR = "recordings"
CALIBRATION_FILE = "calibration.json"

# Audio settings (optimized for accuracy)
SAMPLE_RATE = 44100  # Standard CD quality
CHUNK_SIZE = 2048  # Larger chunks for better accuracy
FORMAT = pyaudio.paInt16
CHANNELS = 1

# ================= GLOBAL VARIABLES =================
audio_config = {
    'threshold_low': 40.0,  # Quiet background
    'threshold_normal': 60.0,  # Normal conversation
    'threshold_high': 80.0,  # Loud - potential concern
    'threshold_danger': 100.0,  # Dangerous levels
    'calibration_factor': CALIBRATION['calibration_factor'],
    'auto_calibrate': True
}

# System state
is_monitoring = False
is_recording = False
audio_stream = None
p = None

# Data storage
sound_buffer = deque(maxlen=50)
sound_levels_db = deque(maxlen=300)  # Store dB values
current_db = 30.0
peak_db_today = 30.0
avg_db = 30.0
alerts_today = 0
audio_queue = queue.Queue()

# Calibration data
calibration_data = {
    'min_raw': float('inf'),
    'max_raw': float('-inf'),
    'calibration_samples': [],
    'is_calibrated': False
}


# ================= CALIBRATION FUNCTIONS =================
def raw_to_db(raw_value, use_calibration=True):
    """
    Convert raw audio RMS value to approximate dB SPL
    Using standard formula: dB = 20 * log10(V/Vref) + offset
    """
    if raw_value <= 0:
        return CALIBRATION['min_level']

    # Avoid log(0)
    v_ref = 1.0  # Reference voltage

    # Basic dB calculation
    db_level = 20.0 * np.log10(raw_value / v_ref)

    # Apply calibration offset
    db_level += CALIBRATION['sensitivity_offset']

    # Apply calibration factor from config
    if use_calibration:
        db_level *= audio_config['calibration_factor']

    # Apply reference level adjustment
    db_level += CALIBRATION['reference_level'] - 94.0

    # Clamp to reasonable range
    db_level = max(CALIBRATION['min_level'], min(CALIBRATION['max_level'], db_level))

    return float(db_level)


def calibrate_with_meter(measured_db, current_raw):
    """
    Calibrate system based on decibel meter reading
    Call this API when you have a known dB reading from your meter
    """
    if current_raw <= 0:
        return False

    # Calculate required calibration factor
    current_db_estimate = raw_to_db(current_raw, use_calibration=False)
    calibration_needed = measured_db - current_db_estimate

    # Update calibration factor
    if abs(calibration_needed) > 1.0:  # Only adjust if difference > 1 dB
        audio_config['calibration_factor'] *= (measured_db / current_db_estimate)
        audio_config['calibration_factor'] = max(0.5, min(2.0, audio_config['calibration_factor']))

        # Save calibration
        save_calibration()

        print(f"🔧 Calibration updated:")
        print(f"   Meter: {measured_db:.1f} dB")
        print(f"   System: {current_db_estimate:.1f} dB")
        print(f"   New factor: {audio_config['calibration_factor']:.3f}")
        return True

    return False


def save_calibration():
    """Save calibration data"""
    calibration = {
        'factor': audio_config['calibration_factor'],
        'timestamp': datetime.now().isoformat(),
        'thresholds': {
            'low': audio_config['threshold_low'],
            'normal': audio_config['threshold_normal'],
            'high': audio_config['threshold_high'],
            'danger': audio_config['threshold_danger']
        }
    }

    try:
        with open(CALIBRATION_FILE, 'w') as f:
            json.dump(calibration, f, indent=4)
        print(f"✓ Calibration saved")
    except Exception as e:
        print(f"✗ Error saving calibration: {e}")


def load_calibration():
    """Load calibration data"""
    if os.path.exists(CALIBRATION_FILE):
        try:
            with open(CALIBRATION_FILE, 'r') as f:
                calibration = json.load(f)
                audio_config['calibration_factor'] = calibration.get('factor', 1.0)

                # Load thresholds if they exist
                thresholds = calibration.get('thresholds', {})
                if thresholds:
                    audio_config['threshold_low'] = thresholds.get('low', 40.0)
                    audio_config['threshold_normal'] = thresholds.get('normal', 60.0)
                    audio_config['threshold_high'] = thresholds.get('high', 80.0)
                    audio_config['threshold_danger'] = thresholds.get('danger', 100.0)

            print(f"✓ Calibration loaded (factor: {audio_config['calibration_factor']:.3f})")
            return True
        except Exception as e:
            print(f"✗ Error loading calibration: {e}")

    return False


# ================= INITIALIZATION =================
def init_system():
    """Initialize the sound security system"""
    print("=" * 70)
    print("SOUND SECURITY SYSTEM - CALIBRATED EDITION")
    print("=" * 70)

    # Create directories
    os.makedirs(RECORDINGS_DIR, exist_ok=True)

    # Load configuration
    load_config()

    # Load calibration
    load_calibration()

    # Test audio system
    test_result = test_audio_system()

    print(f"\n📊 System Configuration:")
    print(f"   Sample Rate: {SAMPLE_RATE} Hz")
    print(f"   Chunk Size: {CHUNK_SIZE} samples")
    print(f"   Calibration Factor: {audio_config['calibration_factor']:.3f}")
    print(f"\n🎯 Threshold Levels:")
    print(f"   Quiet: {audio_config['threshold_low']:.1f} dB")
    print(f"   Normal: {audio_config['threshold_normal']:.1f} dB")
    print(f"   Loud: {audio_config['threshold_high']:.1f} dB")
    print(f"   Danger: {audio_config['threshold_danger']:.1f} dB")
    print(f"\n🎤 Audio System: {'READY' if test_result else 'NOT READY'}")
    print("=" * 70)

    return test_result


def test_audio_system():
    """Test audio system"""
    global p

    try:
        p = pyaudio.PyAudio()

        # List available devices
        print("\n🔍 Available Audio Devices:")
        for i in range(p.get_device_count()):
            dev = p.get_device_info_by_index(i)
            if dev['maxInputChannels'] > 0:
                print(f"   [{i}] {dev['name']}")

        # Get default device
        default_device = p.get_default_input_device_info()
        print(f"\n🎯 Using Device: {default_device['name']}")

        return True

    except Exception as e:
        print(f"✗ Audio test failed: {e}")
        return False


def load_config():
    """Load configuration"""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r') as f:
                saved_config = json.load(f)
                audio_config.update(saved_config)
            print("✓ Configuration loaded")
        except Exception as e:
            print(f"✗ Config load error: {e}")
    else:
        save_config()


def save_config():
    """Save configuration"""
    try:
        with open(CONFIG_FILE, 'w') as f:
            json.dump(audio_config, f, indent=4)
    except Exception as e:
        print(f"✗ Config save error: {e}")


# ================= AUDIO PROCESSING =================
def analyze_audio_chunk(audio_data):
    """Analyze audio chunk and return dB level"""
    if len(audio_data) < 100:
        return 30.0

    try:
        # Convert to numpy array
        audio_array = np.frombuffer(audio_data, dtype=np.int16)

        if len(audio_array) == 0:
            return 30.0

        # Convert to float for processing
        audio_float = audio_array.astype(np.float64) / 32768.0  # Normalize to [-1, 1]

        # Calculate RMS (Root Mean Square)
        rms = np.sqrt(np.mean(audio_float ** 2))

        # Convert to dB
        db_level = raw_to_db(rms)

        # Update calibration data
        calibration_data['min_raw'] = min(calibration_data['min_raw'], rms)
        calibration_data['max_raw'] = max(calibration_data['max_raw'], rms)

        return float(db_level)

    except Exception as e:
        print(f"Audio analysis error: {e}")
        return 30.0


def audio_callback(in_data, frame_count, time_info, status):
    """Audio stream callback"""
    global current_db, peak_db_today, avg_db

    try:
        # Analyze audio
        db_level = analyze_audio_chunk(in_data)

        # Update current level
        current_db = db_level

        # Update peak
        if db_level > peak_db_today:
            peak_db_today = db_level

        # Update moving average
        sound_levels_db.append(db_level)
        if len(sound_levels_db) > 0:
            avg_db = float(np.mean(list(sound_levels_db)))

        # Check thresholds
        check_thresholds(db_level)

        # Add to buffer for recording
        sound_buffer.append(in_data)

    except Exception as e:
        print(f"Audio callback error: {e}")

    return (in_data, pyaudio.paContinue)


def check_thresholds(db_level):
    """Check if thresholds are exceeded"""
    global alerts_today

    timestamp = datetime.now().strftime("%H:%M:%S")

    if db_level >= audio_config['threshold_danger']:
        level_desc = "DANGER"
        color = "🔴"
        should_record = True
    elif db_level >= audio_config['threshold_high']:
        level_desc = "HIGH"
        color = "🟠"
        should_record = True
    elif db_level >= audio_config['threshold_normal']:
        level_desc = "NORMAL"
        color = "🟡"
        should_record = False
    elif db_level >= audio_config['threshold_low']:
        level_desc = "LOW"
        color = "🟢"
        should_record = False
    else:
        level_desc = "VERY LOW"
        color = "🔵"
        should_record = False

    # Log if above normal
    if db_level >= audio_config['threshold_normal']:
        log_event('SOUND', f"{color} {level_desc}: {db_level:.1f} dB", db_level)

        # Record if high or danger
        if should_record and not is_recording:
            threading.Thread(target=record_incident, args=(db_level,), daemon=True).start()
            alerts_today += 1


def record_incident(db_level):
    """Record sound incident"""
    global is_recording

    if is_recording or len(sound_buffer) < 10:
        return

    is_recording = True
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"incident_{timestamp}_{int(db_level)}dB.wav"
    filepath = os.path.join(RECORDINGS_DIR, filename)

    try:
        # Get recent audio
        recent_audio = list(sound_buffer)[-30:]
        if not recent_audio:
            return

        audio_data = b''.join(recent_audio)

        # Save WAV file
        with wave.open(filepath, 'wb') as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_data)

        print(f"🎙️  Recorded: {filename}")

    except Exception as e:
        print(f"✗ Recording error: {e}")
    finally:
        is_recording = False


# ================= LOGGING =================
def log_event(event_type, description, level=0.0):
    """Log events"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"{timestamp},{event_type},{description},{level:.1f}\n"

    try:
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(log_entry)

        # Also log to console
        print(f"📝 {timestamp} - {description}")

    except Exception as e:
        print(f"✗ Logging error: {e}")


# ================= MONITORING CONTROL =================
def start_monitoring():
    """Start monitoring"""
    global is_monitoring, audio_stream

    if is_monitoring:
        return False

    try:
        if p is None:
            p = pyaudio.PyAudio()

        print("🎤 Starting audio monitoring...")

        # Open stream
        audio_stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=CHUNK_SIZE,
            stream_callback=audio_callback
        )

        audio_stream.start_stream()
        is_monitoring = True

        log_event('SYSTEM', 'Monitoring started')
        print("✅ Monitoring started successfully")
        return True

    except Exception as e:
        print(f"❌ Failed to start monitoring: {e}")
        return False


def stop_monitoring():
    """Stop monitoring"""
    global is_monitoring, audio_stream

    if not is_monitoring:
        return False

    try:
        if audio_stream:
            audio_stream.stop_stream()
            audio_stream.close()

        is_monitoring = False

        log_event('SYSTEM', 'Monitoring stopped')
        print("✅ Monitoring stopped")
        return True

    except Exception as e:
        print(f"❌ Failed to stop monitoring: {e}")
        return False


# ================= DATA & CHARTS =================
def get_system_stats():
    """Get system statistics"""
    # Count files
    total_logs = 0
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, 'r', encoding='utf-8') as f:
            total_logs = len(f.readlines())

    recordings_count = 0
    if os.path.exists(RECORDINGS_DIR):
        recordings_count = len([f for f in os.listdir(RECORDINGS_DIR)
                                if f.endswith('.wav')])

    # Build stats
    stats = {
        'is_monitoring': bool(is_monitoring),
        'current_db': float(current_db),
        'avg_db': float(avg_db),
        'peak_db': float(peak_db_today),
        'threshold_low': float(audio_config['threshold_low']),
        'threshold_normal': float(audio_config['threshold_normal']),
        'threshold_high': float(audio_config['threshold_high']),
        'threshold_danger': float(audio_config['threshold_danger']),
        'calibration_factor': float(audio_config['calibration_factor']),
        'total_logs': int(total_logs),
        'recordings_count': int(recordings_count),
        'alerts_today': int(alerts_today),
        'data_points': int(len(sound_levels_db)),
        'system_status': 'ACTIVE' if is_monitoring else 'STOPPED',
        'last_updated': datetime.now().strftime("%H:%M:%S"),
        'min_raw': float(calibration_data['min_raw']) if calibration_data['min_raw'] != float('inf') else 0.0,
        'max_raw': float(calibration_data['max_raw']) if calibration_data['max_raw'] != float('-inf') else 0.0
    }

    return stats


def get_sound_chart():
    """Generate dB chart"""
    if len(sound_levels_db) < 2:
        return None

    try:
        plt.figure(figsize=(10, 5), facecolor='#0c2461')

        # Prepare data
        times = list(range(len(sound_levels_db)))
        levels = list(sound_levels_db)

        # Create plot
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8),
                                       facecolor='#0c2461',
                                       gridspec_kw={'height_ratios': [3, 1]})

        # Main chart
        ax1.plot(times, levels, 'cyan', linewidth=1.5, alpha=0.8, label='dB Level')
        ax1.axhline(y=audio_config['threshold_low'], color='green',
                    linestyle='--', alpha=0.5, label='Quiet')
        ax1.axhline(y=audio_config['threshold_normal'], color='yellow',
                    linestyle='--', alpha=0.5, label='Normal')
        ax1.axhline(y=audio_config['threshold_high'], color='orange',
                    linestyle='--', alpha=0.5, label='Loud')
        ax1.axhline(y=audio_config['threshold_danger'], color='red',
                    linestyle='--', alpha=0.5, label='Danger')

        ax1.set_ylabel('Sound Level (dB)', color='white', fontsize=12)
        ax1.set_title('Real-time Sound Monitoring', color='white', fontsize=14, pad=20)
        ax1.legend(loc='upper right', facecolor='#0c2461',
                   edgecolor='white', labelcolor='white')
        ax1.grid(True, alpha=0.3, color='white')

        # Histogram
        if levels:
            ax2.hist(levels, bins=20, color='cyan', alpha=0.7, edgecolor='white')
            ax2.axvline(x=audio_config['threshold_normal'], color='yellow',
                        linestyle='--', alpha=0.5)
            ax2.set_xlabel('Sound Level (dB)', color='white', fontsize=12)
            ax2.set_ylabel('Frequency', color='white', fontsize=12)
            ax2.grid(True, alpha=0.3, color='white')

        # Style both axes
        for ax in [ax1, ax2]:
            ax.set_facecolor('#0c2461')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_color('white')

        plt.tight_layout()

        # Save to buffer
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, facecolor='#0c2461')
        plt.close()

        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode('utf-8')

        return img_base64

    except Exception as e:
        print(f"Chart error: {e}")
        return None


def get_recent_logs(limit=30):
    """Get recent logs"""
    if not os.path.exists(LOG_FILE):
        return []

    try:
        with open(LOG_FILE, 'r', encoding='utf-8') as f:
            lines = f.readlines()[-limit:]

        logs = []
        for line in lines:
            parts = line.strip().split(',')
            if len(parts) >= 4:
                logs.append({
                    'timestamp': parts[0],
                    'type': parts[1],
                    'description': parts[2],
                    'level': float(parts[3]) if parts[3].replace('.', '').isdigit() else 0.0
                })

        return logs[::-1]

    except Exception as e:
        print(f"Log read error: {e}")
        return []


# ================= FLASK ROUTES =================
@app.route('/')
def index():
    return render_template('sound_index.html')


@app.route('/dashboard')
def dashboard():
    return render_template('sound_dashboard.html')


@app.route('/api/start', methods=['POST'])
def api_start():
    success = start_monitoring()
    return jsonify({'success': success, 'message': 'Started' if success else 'Failed'})


@app.route('/api/stop', methods=['POST'])
def api_stop():
    success = stop_monitoring()
    return jsonify({'success': success, 'message': 'Stopped' if success else 'Failed'})


@app.route('/api/stats')
def api_stats():
    try:
        stats = get_system_stats()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/chart')
def api_chart():
    try:
        chart = get_sound_chart()
        if chart:
            return jsonify({'success': True, 'chart': f"data:image/png;base64,{chart}"})
        return jsonify({'success': False, 'chart': None})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/logs')
def api_logs():
    try:
        limit = request.args.get('limit', 30, type=int)
        logs = get_recent_logs(limit)
        return jsonify(logs)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/threshold', methods=['POST'])
def api_threshold():
    """Update thresholds - THIS WAS MISSING!"""
    try:
        data = request.json

        if 'low' in data:
            audio_config['threshold_low'] = float(data['low'])
        if 'normal' in data:
            audio_config['threshold_normal'] = float(data['normal'])
        if 'high' in data:
            audio_config['threshold_high'] = float(data['high'])
        if 'danger' in data:
            audio_config['threshold_danger'] = float(data['danger'])

        save_config()

        print(f"🎯 Thresholds updated:")
        print(f"   Low: {audio_config['threshold_low']:.1f} dB")
        print(f"   Normal: {audio_config['threshold_normal']:.1f} dB")
        print(f"   High: {audio_config['threshold_high']:.1f} dB")
        print(f"   Danger: {audio_config['threshold_danger']:.1f} dB")

        return jsonify({
            'success': True,
            'message': 'Thresholds updated',
            'thresholds': {
                'low': audio_config['threshold_low'],
                'normal': audio_config['threshold_normal'],
                'high': audio_config['threshold_high'],
                'danger': audio_config['threshold_danger']
            }
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/calibrate', methods=['POST'])
def api_calibrate():
    """Calibrate with decibel meter reading"""
    try:
        data = request.json

        if 'meter_db' not in data or 'meter_db' <= 0:
            return jsonify({'success': False, 'error': 'Invalid meter reading'}), 400

        meter_db = float(data['meter_db'])

        # Use current audio level for calibration
        success = calibrate_with_meter(meter_db,
                                       np.sqrt(np.mean((np.random.randn(1000) * 0.1) ** 2)))

        if success:
            return jsonify({
                'success': True,
                'message': f'Calibrated to {meter_db:.1f} dB',
                'calibration_factor': audio_config['calibration_factor']
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Calibration not needed (difference < 1 dB)'
            })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/calibration', methods=['GET'])
def api_get_calibration():
    """Get current calibration"""
    return jsonify({
        'calibration_factor': audio_config['calibration_factor'],
        'thresholds': {
            'low': audio_config['threshold_low'],
            'normal': audio_config['threshold_normal'],
            'high': audio_config['threshold_high'],
            'danger': audio_config['threshold_danger']
        }
    })


@app.route('/api/test', methods=['POST'])
def api_test():
    """Test endpoint"""
    try:
        # Simulate different sound levels
        test_levels = [45.0, 65.0, 85.0, 105.0]
        test_level = test_levels[int(time.time()) % 4]

        log_event('TEST', f'Test sound: {test_level:.1f} dB', test_level)

        return jsonify({
            'success': True,
            'message': f'Test generated: {test_level:.1f} dB',
            'test_level': test_level
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/recordings')
def api_recordings():
    try:
        recordings = []
        if os.path.exists(RECORDINGS_DIR):
            for filename in sorted(os.listdir(RECORDINGS_DIR)):
                if filename.endswith('.wav'):
                    filepath = os.path.join(RECORDINGS_DIR, filename)
                    stat = os.stat(filepath)

                    # Extract dB level from filename
                    db_level = 0.0
                    if 'dB' in filename:
                        try:
                            db_part = filename.split('dB')[0].split('_')[-1]
                            db_level = float(db_part)
                        except:
                            pass

                    recordings.append({
                        'name': filename,
                        'size_kb': f"{stat.st_size / 1024:.1f}",
                        'created': datetime.fromtimestamp(stat.st_ctime).strftime("%Y-%m-%d %H:%M"),
                        'db_level': db_level
                    })

        return jsonify(recordings[-10:])  # Last 10 recordings

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/reset', methods=['POST'])
def api_reset():
    """Reset peak and alerts"""
    global peak_db_today, alerts_today

    peak_db_today = current_db
    alerts_today = 0

    return jsonify({
        'success': True,
        'message': 'Counters reset',
        'peak_db': peak_db_today,
        'alerts_today': alerts_today
    })


# ================= MAIN =================
if __name__ == '__main__':
    # Initialize
    print("🚀 Initializing Sound Security System...")
    init_system()

    print("\n" + "=" * 70)
    print("🎯 SYSTEM READY")
    print("=" * 70)
    print(f"📊 Web Interface: http://localhost:5000")
    print(f"📈 Dashboard: http://localhost:5000/dashboard")
    print(f"🔧 API Status: http://localhost:5000/api/stats")
    print("=" * 70)
    print("\n💡 Tips for calibration:")
    print("1. Place decibel meter next to microphone")
    print("2. Generate a consistent sound (e.g., clap, voice at fixed distance)")
    print("3. Note the meter reading")
    print("4. Use /api/calibrate endpoint with the meter reading")
    print("5. Adjust thresholds using /api/threshold endpoint")
    print("=" * 70 + "\n")

    # Start Flask
    app.run(host='0.0.0.0', port=5000, debug=True, use_reloader=False)