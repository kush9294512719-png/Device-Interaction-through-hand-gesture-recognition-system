import cv2
import mediapipe as mp
import pyautogui
import pydirectinput
import numpy as np
import screen_brightness_control as sbc
import time

# --- INITIAL SETUP ---
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.8, min_tracking_confidence=0.8, max_num_hands=2)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()

cv2.namedWindow("AI Master Controller", cv2.WINDOW_NORMAL)

# --- GLOBAL VARIABLES ---
modes = ["MOUSE", "KEYBOARD", "UTILITY", "GAMING"]
mode_idx = 0
current_mode = modes[mode_idx]

fist_sequence = 0
last_fist_time = 0
hands_were_open = True
ploc_x, ploc_y = 0, 0
prev_y_scroll = prev_y_vol = prev_y_bri = 0
last_switch_time = last_play_pause_time = 0
is_alt_down = False
finalText = ""
clickCounter = 0
last_game_act = "center"

# --- KEYBOARD LAYOUT ---
kb_keys = [["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
           ["A", "S", "D", "F", "G", "H", "J", "K", "L", "Z"],
           ["X", "C", "V", "B", "N", "M", "ENTER", "BACK"],
           ["SPACE"]]

class Button():
    def __init__(self, pos, text, size):
        self.pos = pos
        self.text = text
        self.size = size

def get_dist(p1, p2):
    return ((p1.x - p2.x)**2 + (p1.y - p2.y)**2)**0.5

def is_fist(hand_lms):
    tips = [8, 12, 16, 20]
    for tip in tips:
        if hand_lms.landmark[tip].y < hand_lms.landmark[tip - 2].y:
            return False
    return True

while True:
    success, img = cap.read()
    if not success: break
    img = cv2.flip(img, 1)
    h, w, _ = img.shape
    
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_img)

    # Keyboard buttons calculate karna
    buttonList = []
    bw, bh = w // 11, h // 8
    for i, row in enumerate(kb_keys):
        for j, key in enumerate(row):
            if key == "SPACE":
                buttonList.append(Button([w//2 - bw*2, bh*6], key, [bw*4, bh]))
            elif key == "ENTER":
                buttonList.append(Button([bw*j + 30, bh*i + bh*2], key, [bw + 30, bh]))
            elif key == "BACK":
                buttonList.append(Button([bw*j + 70, bh*i + bh*2], key, [bw + 30, bh]))
            else:
                buttonList.append(Button([bw*j + 30, bh*i + bh*2], key, [bw, bh]))

    if results.multi_hand_landmarks:
        num_h = len(results.multi_hand_landmarks)
        
        # --- 1. DUAL FIST MODE CHANGE ---
        if num_h == 2:
            f1 = is_fist(results.multi_hand_landmarks[0])
            f2 = is_fist(results.multi_hand_landmarks[1])
            if hands_were_open and f1 and f2:
                if time.time() - last_fist_time < 1.2:
                    fist_sequence += 1
                else:
                    fist_sequence = 1
                last_fist_time = time.time()
                hands_were_open = False
                if fist_sequence >= 2:
                    mode_idx = (mode_idx + 1) % len(modes)
                    current_mode = modes[mode_idx]
                    fist_sequence = 0
            if not (f1 and f2): hands_were_open = True

        # Hand Data Extraction for Utility Mode
        hand_data = {}
        for idx, hand_handedness in enumerate(results.multi_handedness):
            label = hand_handedness.classification[0].label
            hand_data[label] = results.multi_hand_landmarks[idx].landmark
        
        primary_lm = results.multi_hand_landmarks[0].landmark

        # --- 2. MODE EXECUTION ---

        if current_mode == "MOUSE":
            dist_idx = get_dist(primary_lm[4], primary_lm[8])
            dist_mid = get_dist(primary_lm[4], primary_lm[12])
            dist_ring = get_dist(primary_lm[4], primary_lm[16])
            if dist_idx < 0.05 and dist_mid > 0.05:
                cx, cy = int(primary_lm[8].x * w), int(primary_lm[8].y * h)
                x3 = np.interp(cx, (100, w-100), (0, screen_w))
                y3 = np.interp(cy, (100, h-100), (0, screen_h))
                cloc_x = ploc_x + (x3 - ploc_x)/5
                cloc_y = ploc_y + (y3 - ploc_y)/5
                pyautogui.moveTo(cloc_x, cloc_y)
                ploc_x, ploc_y = cloc_x, cloc_y
            elif dist_mid < 0.05 and dist_idx > 0.05:
                pyautogui.click()
                time.sleep(0.2)
            elif dist_ring < 0.05:
                pyautogui.rightClick()
                time.sleep(0.2)
            elif dist_idx < 0.05 and dist_mid < 0.05:
                curr_y = primary_lm[8].y
                if prev_y_scroll != 0: pyautogui.scroll(25 if prev_y_scroll > curr_y else -25)
                prev_y_scroll = curr_y

        elif current_mode == "KEYBOARD":
            cv2.rectangle(img, (20, 20), (w-20, bh*2-20), (30, 30, 30), cv2.FILLED)
            cv2.putText(img, finalText, (40, bh+20), cv2.FONT_HERSHEY_PLAIN, 3, (255, 255, 255), 3)
            for btn in buttonList:
                bx, by = btn.pos
                bw_b, bh_b = btn.size
                cv2.rectangle(img, (bx, by), (bx+bw_b, by+bh_b), (150, 0, 150), cv2.FILLED)
                cv2.putText(img, btn.text, (bx+10, by+bh_b-20), cv2.FONT_HERSHEY_PLAIN, 2, (255, 255, 255), 2)
                ix, iy = int(primary_lm[8].x * w), int(primary_lm[8].y * h)
                if bx < ix < bx+bw_b and by < iy < by+bh_b:
                    cv2.rectangle(img, (bx, by), (bx+bw_b, by+bh_b), (0, 200, 0), cv2.FILLED)
                    if get_dist(primary_lm[8], primary_lm[4]) < 0.03 and clickCounter == 0:
                        if btn.text == "SPACE": pyautogui.press("space"); finalText += " "
                        elif btn.text == "BACK": pyautogui.press("backspace"); finalText = finalText[:-1]
                        elif btn.text == "ENTER": pyautogui.press("enter"); finalText = ""
                        else: pyautogui.press(btn.text.lower()); finalText += btn.text
                        clickCounter = 1
            if clickCounter > 0:
                clickCounter += 1
                if clickCounter > 10: clickCounter = 0

        elif current_mode == "UTILITY":
            # --- FIX: UTILITY DETECTION REWRITTEN ---
            if 'Left' in hand_data and 'Right' in hand_data:
                l_idx = hand_data['Left'][8]
                r_idx = hand_data['Right'][8]
                l_mid = hand_data['Left'][12]
                r_mid = hand_data['Right'][12]
                l_palm = hand_data['Left'][9]

                # Volume (Index Fingers)
                if get_dist(l_idx, r_idx) < 0.05:
                    mid_y = (l_idx.y + r_idx.y) / 2
                    if prev_y_vol != 0:
                        if prev_y_vol - mid_y > 0.01: pyautogui.press('volumeup')
                        elif mid_y - prev_y_vol > 0.01: pyautogui.press('volumedown')
                    prev_y_vol = mid_y
                    cv2.putText(img, "VOLUME", (w//2-50, 50), 1, 2, (0, 255, 255), 2)

                # Brightness (Middle Fingers)
                if get_dist(l_mid, r_mid) < 0.05:
                    mid_y = (l_mid.y + r_mid.y) / 2
                    if prev_y_bri != 0:
                        if prev_y_bri - mid_y > 0.01: sbc.set_brightness('+5')
                        elif mid_y - prev_y_bri > 0.01: sbc.set_brightness('-5')
                    prev_y_bri = mid_y
                    cv2.putText(img, "BRIGHTNESS", (w//2-70, 100), 1, 2, (255, 255, 0), 2)

                # Play/Pause (Right Index on Left Palm)
                if get_dist(r_idx, l_palm) < 0.06:
                    if time.time() - last_play_pause_time > 4:
                        pyautogui.press('playpause')
                        last_play_pause_time = time.time()
                    cv2.putText(img, "PLAY/PAUSE", (w//2-70, h//2), 1, 2, (0, 255, 0), 2)

            # Single Hand Features (Screenshot & App Switch)
            for label, lm in hand_data.items():
                if label == 'Left' and get_dist(lm[4], lm[8]) < 0.05 and get_dist(lm[4], lm[12]) < 0.05:
                    pyautogui.hotkey('win', 'prtsc')
                    time.sleep(0.5)
                if get_dist(lm[4], lm[20]) < 0.05:
                    if time.time() - last_switch_time > 1:
                        if not is_alt_down: pyautogui.keyDown('alt'); is_alt_down = True
                        pyautogui.press('tab'); last_switch_time = time.time()
                elif is_alt_down: pyautogui.keyUp('alt'); is_alt_down = False

        elif current_mode == "GAMING":
            cx_min, cx_max, cy_min, cy_max = w//3, 2*w//3, h//3, 2*h//3
            cv2.line(img, (0, cy_min), (w, cy_min), (0, 255, 0), 2)
            cv2.line(img, (0, cy_max), (w, cy_max), (0, 0, 255), 2)
            cv2.line(img, (cx_min, cy_min), (cx_min, cy_max), (255, 255, 0), 2)
            cv2.line(img, (cx_max, cy_min), (cx_max, cy_max), (255, 0, 255), 2)
            ix, iy = int(primary_lm[8].x * w), int(primary_lm[8].y * h)
            if iy < cy_min and last_game_act != "up": pydirectinput.press('up'); last_game_act = "up"
            elif iy > cy_max and last_game_act != "down": pydirectinput.press('down'); last_game_act = "down"
            elif ix < cx_min and (cy_min < iy < cy_max) and last_game_act != "left": pydirectinput.press('left'); last_game_act = "left"
            elif ix > cx_max and (cy_min < iy < cy_max) and last_game_act != "right": pydirectinput.press('right'); last_game_act = "right"
            elif cx_min < ix < cx_max and cy_min < iy < cy_max: last_game_act = "center"

        for h_lms in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, h_lms, mp_hands.HAND_CONNECTIONS)

    cv2.putText(img, f"MODE: {current_mode}", (10, h-20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("AI Master Controller", img)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()