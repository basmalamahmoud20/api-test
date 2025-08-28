from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import paho.mqtt.client as mqtt
from langchain.agents import initialize_agent, AgentType
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
import threading
import time
import os
from supabase import create_client, Client
from datetime import datetime
import sys

# --- إعداد متغيرات البيئة (Environment Variables) ---
# القيم دي هتتحدد على منصة Render
BROKER = os.getenv("MQTT_BROKER", "broker.hivemq.com")
PORT = int(os.getenv("MQTT_PORT", 1883))
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# تأكد إن كل المتغيرات الحساسة موجودة. لو أي واحد ناقص، التطبيق مش هيشتغل
if not all([SUPABASE_URL, SUPABASE_KEY, GOOGLE_API_KEY]):
    print("Error: Missing one or more required environment variables.")
    print("Please set SUPABASE_URL, SUPABASE_KEY, and GOOGLE_API_KEY.")
    sys.exit(1) # التطبيق هيقف لو فيه مشكلة في المتغيرات

# MQTT Setup
TOPIC_LED = "safe/led"
TOPIC_SERVO = "safe/servo"
TOPIC_IR = "safe/ir"
TOPIC_LDR = "safe/ldr"
TOPIC_PASSWORD = "safe/password"
TOPIC_BUZZER = "safe/buzzer"
TOPIC_REQUEST_UPDATE = "safe/request_update"

# Supabase Setup
# تأكد من أن SUPABASE_URL و SUPABASE_KEY ليسا None قبل إنشاء العميل
if SUPABASE_URL and SUPABASE_KEY:
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
else:
    supabase = None
    print("Warning: Supabase client not initialized due to missing environment variables.")


# Flask App setup - تحديد مجلدات الـ templates والـ static
app = Flask(__name__, template_folder='templates', static_folder='static')
CORS(app) # تفعيل الـ CORS عشان الـ chatbot.html يقدر يتواصل مع الـ API

# Global state variables - لحفظ آخر قراءات الحساسات
latest_ir = None
latest_ldr = None

# MQTT Client setup
mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

def on_connect(client, userdata, flags, rc, properties=None):
    """Callback عند الاتصال بسيرفر MQTT"""
    if rc == 0:
        print("Connected to MQTT broker successfully.")
        client.subscribe(TOPIC_IR)
        client.subscribe(TOPIC_LDR)
        print(f"Subscribed to topics: {TOPIC_IR}, {TOPIC_LDR}")
    else:
        print(f"Failed to connect to MQTT broker, return code {rc}")

def on_message(client, userdata, msg):
    """Callback عند استلام رسالة MQTT"""
    global latest_ir, latest_ldr
    
    payload_str = msg.payload.decode()
    
    if msg.topic == TOPIC_IR:
        try:
            latest_ir = int(payload_str)
            log_to_supabase(f"IR sensor reading: {latest_ir}")
        except ValueError:
            print(f"Received non-integer IR payload: {payload_str}")
    
    elif msg.topic == TOPIC_LDR:
        try:
            latest_ldr = int(payload_str)
            log_to_supabase(f"LDR sensor reading: {latest_ldr}")
        except ValueError:
            print(f"Received non-integer LDR payload: {payload_str}")

# ربط الـ callbacks بالـ MQTT client
mqtt_client.on_connect = on_connect
mqtt_client.on_message = on_message

# محاولة الاتصال بـ MQTT Loop
try:
    mqtt_client.connect(BROKER, PORT, 60)
    mqtt_client.loop_start() # تشغيل الـ loop في خلفية منفصلة
except Exception as e:
    print(f"Failed to connect to MQTT broker at {BROKER}:{PORT}. Error: {e}")
    # هنا ممكن التطبيق يكمل بس هيطلع تحذير، أو ممكن تختار يوقف لو الـ MQTT ضروري

# Function to log messages to Supabase
def log_to_supabase(message):
    """تسجيل الرسائل في قاعدة بيانات Supabase"""
    if supabase: # تأكد أن Supabase client تم تهيئته
        try:
            data = {
                "message": message,
                "created_at": datetime.now().isoformat()
            }
            supabase.table("Chatbot").insert(data).execute()
            # print(f"Logged to Supabase: {message}") # ممكن توقفها عشان اللوجز الكتير في الـ production
        except Exception as e:
            print(f"Error logging to Supabase: {e}. Message: {message}")
    else:
        print(f"Supabase client not initialized, skipping log: {message}")


# --- Tool Functions للـ LangChain Agent ---
@tool
def get_ir_reading():
    """Get the latest IR sensor reading. Returns "IR reading not available" if no data."""
    result = str(latest_ir) if latest_ir is not None else "IR reading not available"
    log_to_supabase(f"IR reading requested: {result}")
    return result

@tool
def get_ldr_reading():
    """Get the latest LDR sensor reading. Returns "LDR reading not available" if no data."""
    result = str(latest_ldr) if latest_ldr is not None else "LDR reading not available"
    log_to_supabase(f"LDR reading requested: {result}")
    return result

@tool
def turn_led_on():
    """Turn the LED on."""
    mqtt_client.publish(TOPIC_LED, "on")
    log_to_supabase("LED turned on")
    return "LED turned on"

@tool
def turn_led_off():
    """Turn the LED off."""
    mqtt_client.publish(TOPIC_LED, "off")
    log_to_supabase("LED turned off")
    return "LED turned off"

@tool
def open_door():
    """Open the safe door. This action sends a password to the safe."""
    mqtt_client.publish(TOPIC_PASSWORD, "1234")
    log_to_supabase("Door opening command sent")
    return "Door opening command sent"

@tool
def close_door():
    """Close the safe door."""
    mqtt_client.publish(TOPIC_SERVO, "0")
    log_to_supabase("Door closing command sent")
    return "Door closing command sent"

@tool
def activate_buzzer():
    """Activate the buzzer alarm."""
    mqtt_client.publish(TOPIC_BUZZER, "on")
    log_to_supabase("Buzzer activated")
    return "Buzzer activated"

@tool
def deactivate_buzzer():
    """Deactivate the buzzer alarm."""
    mqtt_client.publish(TOPIC_BUZZER, "off")
    log_to_supabase("Buzzer deactivated")
    return "Buzzer deactivated"

@tool
def get_system_status():
    """Get the current status of all system components, including IR and LDR readings."""
    status = ""
    if latest_ir is not None:
        status += f"IR: {'detected' if latest_ir == 1 else 'not detected'}"
    if latest_ldr is not None:
        if status: status += ", "
        status += f"LDR: {latest_ldr}"
    result = status or "No sensor data available"
    log_to_supabase(f"System status requested: {result}")
    return result

@tool
def get_access_logs():
    """Get the 10 most recent access logs from the database."""
    if supabase: # تأكد أن Supabase client تم تهيئته
        try:
            response = supabase.table("Chatbot").select("*").order("created_at", desc=True).limit(10).execute()
            logs = response.data
            if logs:
                result = "Recent access logs:\n"
                for log in logs:
                    result += f"{log['created_at']}: {log['message']}\n"
                return result
            else:
                return "No access logs found"
        except Exception as e:
            print(f"Error fetching access logs from Supabase: {e}")
            return "Error fetching access logs."
    else:
        return "Supabase client not initialized, cannot fetch logs."


# جمع كل الـ tools في قائمة واحدة
tools = [
    get_ir_reading,
    get_ldr_reading,
    turn_led_on,
    turn_led_off,
    open_door,
    close_door,
    activate_buzzer,
    deactivate_buzzer,
    get_system_status,
    get_access_logs,
]

system_prompt = """
You are an IoT safe system assistant. You control a secure safe with the following components:
- IR sensor: detects motion near the safe
- LDR sensor: measures light levels
- LED: indicates status
- Servo motor: opens and closes the safe door
- Buzzer: sounds an alarm
- Database: stores access logs with timestamps

Available tools:
- get_ir_reading -> returns latest IR sensor value (0 or 1, 1 means detected)
- get_ldr_reading -> returns latest LDR sensor value (0-4095)
- turn_led_on -> turns the LED on
- turn_led_off -> turns the LED off
- open_door -> opens the safe door
- close_door -> closes the safe door
- activate_buzzer -> activates the buzzer alarm
- deactivate_buzzer -> deactivates the buzzer alarm
- get_system_status -> returns current status of all components
- get_access_logs -> returns recent access logs from the database

Rules:
1. ALWAYS use the tools - just call the appropriate tool.
2. For security reasons, you can only open the door with the correct password.
3. All actions are automatically logged to the database.
4. None of the tools require any parameters - just call them by name.
"""

# إعداد الـ LLM (الموديل اللغوي الكبير)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash", # تأكد إن الموديل ده متاح ليك
    google_api_key=GOOGLE_API_KEY
)

# إعداد الـ LangChain Agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.STRUCTURED_CHAT_ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True, # خليها True في التطوير عشان تشوف خطوات الـ agent
    handle_parsing_errors=True,
    return_only_outputs=True
)

# --- Flask Routes ---
@app.route('/')
def index():
    """بيقدم صفحة الـ chatbot HTML الرئيسية."""
    return render_template('chatbot.html')

@app.route('/chat', methods=['POST'])
def chat():
    """مسار الـ API الرئيسي للـ chatbot."""
    data = request.get_json()
    user_input = data.get('text', '')
    
    log_to_supabase(f"User query: {user_input}")
    
    try:
        reply = agent.invoke({
            "input": f"{system_prompt}\nUser: {user_input}"
        })
        assistant_response = reply.get('output', 'Sorry, I couldn\'t process that request.')
    except Exception as e: # هذا هو الـ except block المفقود!
        print(f"Error during agent invocation: {e}")
        assistant_response = "An internal error occurred. Please try again."
    
    log_to_supabase(f"Assistant response: {assistant_response}")
    
    return jsonify({'reply': assistant_response})

@app.route('/status', methods=['GET'])
def status():
    """بيرجع حالة الحساسات الأخيرة."""
    return jsonify({
        'ir_sensor': latest_ir,
        'ldr_sensor': latest_ldr
    })

@app.route('/logs', methods=['GET'])
def get_logs_api():
    """بيرجع الـ logs من Supabase عن طريق الـ API."""
    limit = request.args.get('limit', 10, type=int)
    try:
        response = supabase.table("Chatbot").select("*").order("created_at", desc=True).limit(limit).execute()
        return jsonify(response.data)
    except Exception as e:
        print(f"Error fetching logs for API: {e}")
        return jsonify({"error": "Failed to retrieve logs"}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """مسار لفحص حالة الخدمة (Render/Docker)"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'services': {
            'mqtt': mqtt_client.is_connected(),
            'supabase': supabase is not None # تحقق من أن supabase client تم تهيئته
        }
    })

# Background thread to periodically request sensor updates
def sensor_update_loop():
    """ثرد في الخلفية لطلب تحديثات الحساسات من الـ ESP32."""
    while True:
        try:
            # ده بيطلب من الـ ESP32 يبعت تحديثات الحساسات
            if mqtt_client.is_connected():
                mqtt_client.publish(TOPIC_REQUEST_UPDATE, "1") 
            else:
                print("MQTT client not connected, skipping sensor update request.")
            time.sleep(5) # كل 5 ثواني
        except Exception as e:
            print(f"Error in sensor update loop: {e}")
            time.sleep(5) # حاول تاني بعد 5 ثواني حتى لو فيه خطأ

# تشغيل الـ thread بتاع تحديث الحساسات في الخلفية
sensor_thread = threading.Thread(target=sensor_update_loop, daemon=True)
sensor_thread.start()

if __name__ == '__main__':
    # وضع الـ Debug مفروض يكون False في الإنتاج
    debug_mode = os.getenv("FLASK_DEBUG", "False").lower() == "true"
    # Render هيدي بورت (PORT) خاص بيه، وهنستخدم 0.0.0.0 عشان يستقبل طلبات من أي مكان
    # في الـ production، Render هيحدد الـ PORT، ولو مش موجود هنستخدم 8000 كـ default
    app.run(host='0.0.0.0', port=int(os.getenv("PORT", 8000)), debug=debug_mode)

