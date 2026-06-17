import streamlit as st
import pickle
import numpy as np
import random
from sklearn.neural_network import MLPClassifier

# ==========================================
# 🧠 THE BLUEPRINT PATH (CRUCIAL FOR PICKLE)
# ==========================================
class NeuralBingoBot:
    def __init__(self, name, hidden_layers):
        self.name = name
        self.wins = 0
        self.brain = MLPClassifier(
            hidden_layer_sizes=hidden_layers, 
            max_iter=1, 
            random_state=random.randint(1, 1000)
        )
        self.is_trained = False
        self.reset_board()

    def reset_board(self):
        self.board = np.random.choice(range(1, 26), size=(5, 5), replace=False)
        self.marks = np.zeros((5, 5), dtype=int)

    def set_manual_board(self, custom_matrix):
        self.board = np.array(custom_matrix)
        self.marks = np.zeros((5, 5), dtype=int)

    def mark_number(self, number):
        if number in self.board:
            row, col = np.where(self.board == number)
            self.marks[row[0], col[0]] = 1

    def get_state_vector(self):
        return self.marks.flatten()

    def choose_number(self, called_numbers):
        available_numbers = [n for n in range(1, 26) if n not in called_numbers]
        if not available_numbers:
            return None

        if not self.is_trained:
            return random.choice(available_numbers)

        best_num = available_numbers[0]
        highest_confidence = -1.0
        
        for num in available_numbers:
            temp_marks = self.marks.copy()
            if num in self.board:
                row, col = np.where(self.board == num)
                temp_marks[row[0], col[0]] = 1
            
            state_input = temp_marks.flatten().reshape(1, -1)
            prob = self.brain.predict_proba(state_input)[0][1] 
            
            if prob > highest_confidence:
                highest_confidence = prob
                best_num = num
                
        return best_num

    def train_brain(self, game_history, won):
        if not game_history:
            return
        X = np.array(game_history)
        y = np.array([1 if won else 0] * len(game_history))
        self.brain.partial_fit(X, y, classes=[0, 1])
        self.is_trained = True

    # Modified to return the exact line count integer
    def get_line_count(self):
        completed_lines = 0
        completed_lines += np.sum(np.sum(self.marks, axis=0) == 5)
        completed_lines += np.sum(np.sum(self.marks, axis=1) == 5)
        if np.sum(np.diag(self.marks)) == 5:
            completed_lines += 1
        if np.sum(np.diag(np.fliplr(self.marks))) == 5:
            completed_lines += 1
        return completed_lines

    def check_win(self):
        return self.get_line_count() >= 5


# ==========================================
# 🎨 STREAMLIT GUI DESIGN WITH LIVE SCOREBOARD
# ==========================================
st.set_page_config(page_title="Neural Bingo Arena", layout="wide")
st.title("🤖 Human vs. Sweat-Shower AI Bingo")
st.write("Complete **5 total lines** to call BINGO and beat the 100k Neural Network!")

# 1. Load your 100k brain safely into the web server using the blueprint above
@st.cache_resource
def load_sweat_shower_bot():
    with open("bot_alpha_deep_brain.pkl", "rb") as f:
        return pickle.load(f)

ai_bot = load_sweat_shower_bot()

# 2. Sidebar Layout Controls
st.sidebar.header("⚙️ Board Configurations")
human_setup_mode = st.sidebar.radio("Your Grid Fill Mode:", ["Randomly Fill Mine", "Manually Place Mine"])
ai_setup_mode = st.sidebar.radio("AI Grid Fill Mode:", ["Randomly Fill AI", "Manually Place AI"])

# 3. Session State Engine Initialization
if "game_active" not in st.session_state:
    st.session_state.game_active = True
    st.session_state.called_numbers = set()
    st.session_state.winner = None
    st.session_state.boards_ready = False
    
    # Initialize basic states for Human Player Tracker
    st.session_state.human_board = np.random.choice(range(1, 26), size=(5, 5), replace=False)
    st.session_state.human_marks = np.zeros((5, 5), dtype=int)
    ai_bot.reset_board()

# Helper function to get human lines count calculation matrix
def get_human_line_count(marks):
    completed_lines = 0
    completed_lines += np.sum(np.sum(marks, axis=0) == 5)
    completed_lines += np.sum(np.sum(marks, axis=1) == 5)
    if np.sum(np.diag(marks)) == 5:
        completed_lines += 1
    if np.sum(np.diag(np.fliplr(marks))) == 5:
        completed_lines += 1
    return completed_lines

# --- INTERACTIVE CONFIGURATION FORM STAGE ---
if not st.session_state.boards_ready:
    st.subheader("🛠️ Setup Arena Grids")
    
    setup_col1, setup_col2 = st.columns(2)
    default_vals = list(range(1, 26))
    
    with setup_col1:
        st.write("### Your Board Customization")
        h_matrix = []
        if human_setup_mode == "Manually Place Mine":
            for r in range(5):
                cols = st.columns(5)
                row_vals = []
                for c in range(5):
                    val = cols[c].number_input(f"H-R{r+1}C{c+1}", 1, 25, default_vals[r*5+c], key=f"h_{r}_{c}")
                    row_vals.append(val)
                h_matrix.append(row_vals)
        else:
            st.success("🎲 Set to auto-generate a random matrix layout for you.")

    with setup_col2:
        st.write("### AI Board Customization")
        ai_matrix = []
        if ai_setup_mode == "Manually Place AI":
            for r in range(5):
                cols = st.columns(5)
                row_vals = []
                for c in range(5):
                    val = cols[c].number_input(f"AI-R{r+1}C{c+1}", 1, 25, default_vals[r*5+c], key=f"ai_{r}_{c}")
                    row_vals.append(val)
                ai_matrix.append(row_vals)
        else:
            st.success("🎲 Set to auto-generate a random matrix layout for the AI.")

    if st.button("🚀 Verify & Start Match"):
        if human_setup_mode == "Manually Place Mine":
            flat_h = [item for sublist in h_matrix for item in sublist]
            if len(set(flat_h)) != 25:
                st.error("Error: Your custom board contains duplicate numbers.")
                st.stop()
            st.session_state.human_board = np.array(h_matrix)
            
        if ai_setup_mode == "Manually Place AI":
            flat_ai = [item for sublist in ai_matrix for item in sublist]
            if len(set(flat_ai)) != 25:
                st.error("Error: The custom AI board contains duplicate numbers.")
                st.stop()
            ai_bot.set_manual_board(ai_matrix)

        st.session_state.boards_ready = True
        st.rerun()

# --- TERMINAL WINNER WINDOWS BANNER ---
if st.session_state.winner:
    if st.session_state.winner == "Human":
        st.balloons()
        st.success("🏆 BINGO! You cleared 5 full lines and defeated the 100k Neural Network!")
    else:
        st.error(f"💀 BINGO! The AI Bot ({ai_bot.name}) completed 5 lines first and took the win.")
    
    if st.button("Play New Match"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# --- ACTIVE PLAYING MATCH ARENA ---
if st.session_state.boards_ready:
    
    # Calculate counts dynamically before drawing metrics
    human_lines = get_human_line_count(st.session_state.human_marks)
    ai_lines = ai_bot.get_line_count()
    
    # 📊 LIVE SCOREBOARD HEADER
    score_col1, score_col2 = st.columns(2)
    score_col1.metric(label="👤 Your Completed Lines", value=f"{human_lines} / 5", delta=int(human_lines) if human_lines > 0 else None)
    score_col2.metric(label="🤖 AI's Completed Lines", value=f"{ai_lines} / 5", delta=int(ai_lines) if ai_lines > 0 else None, delta_color="inverse")
    
    st.markdown("---")

    control_col, board_col1, board_col2 = st.columns([1, 2, 2])
    
    with control_col:
        st.subheader("🎮 Call Panel")
        st.write(f"**Numbers Called:**\n`{sorted(list(st.session_state.called_numbers))}`")
        
        if not st.session_state.winner:
            user_choice = st.number_input("Call a number (1-25):", 1, 25, step=1, key="active_turn_call")
            
            if st.button("Confirm Call"):
                if user_choice in st.session_state.called_numbers:
                    st.warning("Number already called!")
                else:
                    st.session_state.called_numbers.add(user_choice)
                    
                    if user_choice in st.session_state.human_board:
                        hr, hc = np.where(st.session_state.human_board == user_choice)
                        st.session_state.human_marks[hr[0], hc[0]] = 1
                    
                    ai_bot.mark_number(user_choice)
                    
                    if ai_bot.check_win() or get_human_line_count(st.session_state.human_marks) >= 5:
                        if get_human_line_count(st.session_state.human_marks) >= 5:
                            st.session_state.winner = "Human"
                        else:
                            st.session_state.winner = "AI"
                    else:
                        ai_move = ai_bot.choose_number(st.session_state.called_numbers)
                        if ai_move:
                            st.session_state.called_numbers.add(ai_move)
                            
                            if ai_move in st.session_state.human_board:
                                hr, hc = np.where(st.session_state.human_board == ai_move)
                                st.session_state.human_marks[hr[0], hc[0]] = 1
                            
                            ai_bot.mark_number(ai_move)
                            st.toast(f"🤖 AI called: {ai_move}")
                            
                            if ai_bot.check_win():
                                st.session_state.winner = "AI"
                            elif get_human_line_count(st.session_state.human_marks) >= 5:
                                st.session_state.winner = "Human"
                    st.rerun()

    with board_col1:
        st.subheader("👤 Your Board Grid")
        display_human_grid = []
        for r in range(5):
            row_display = []
            for c in range(5):
                num = st.session_state.human_board[r, c]
                marked = st.session_state.human_marks[r, c]
                row_display.append(f"❌ {num}" if marked else f"📄 {num}")
            display_human_grid.append(row_display)
        st.table(display_human_grid)

    with board_col2:
        st.subheader("🎯 AI Bot's Marks Matrix")
        st.dataframe(ai_bot.marks, use_container_width=True)
        with st.expander("👀 Inspect AI Layout Values"):
            st.write(ai_bot.board)