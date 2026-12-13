import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import time
import multiprocessing
from numba import jit

start_time = time.time()  # время начала выполнения

sigma_M = 30
Gamma_0 = 1.0 #гидродинамический лоренц-фактор на оси джета
h_0 = 1*10**(1) #магнитное поле на расстоянии одного R_L от центральной машины в Гс
c = 3*10**10 #скорость света в см/c
G = 6.67*10**(-8) #гравитационная постоянная в системе СГС
M = 1*10**5 * 2*10**33 #масса компактного объекта в г
#M = 2*10**33 #масса Солнца в г
r_g = 2*G*M/c**2 #гравитационный радиус в см
R_L = 10*r_g #радиус светового цилиндра в см
R_L = 10**(9)
m_e = 9.1*10**(-28) #масса электрона в г
q = 4.8 * 10**(-10) #заряд электрона в системе СГС
t_0 = R_L/c #обезразмеривание времени

P_0 = 4.5 * 10**(-10) #давление в дин/см^2 для M87
z_00 = 220 * 3.086 * 10**18 #характерное расстояние вдоль оси джета в см для M87
z_00 = z_00/10**16 #характерное безразмерное расстояние вдоль оси джета для M87
Psi_0 = np.pi #полный магнитный поток!
r_jet_cr = np.sqrt(Gamma_0*sigma_M) #в световых цилиндрах R_L (безразмерная)
r_core = 1 #в световых цилиндрах R_L (безразмерная)

delta = 10**(-4) #анти-поломка программы - малая добавка delta

Omega = 1

print(r_jet_cr)

#Формулы для ЭМ полей через магнитный поток
@jit(nopython=True)
def norm(x,y,z):
    r = np.sqrt(x**2 + y**2 + z**2)
    return r

@jit(nopython=True)
def r_jet(z):
    r_jet = (Psi_0**2*h_0**2/(8*np.pi**3*P_0*z_00**2))**(1/4) * z**(2/4)
    return r_jet #форма джета в единицах R_L (безразмерная)

@jit(nopython=True)
def k(z):
    k = 4.5*sigma_M*(r_jet(z)/(6*sigma_M))**(0.65) * (1 + (r_jet(z)/(6*sigma_M))**2)**(0.15)
    return k

@jit(nopython=True)
def epsilon(x,y,z):
    rho = norm(x,y,0)
    epsilon = 1/2/(Gamma_0 + sigma_M*rho/k(z))**2
    return epsilon

@jit(nopython=True)
def alpha(z):
    a = 0.52*sigma_M**(0.18)
    c_0 = 2.8 * sigma_M**(0.22)
    s = r_jet(z) - r_jet_cr
    if s <= 0:
        return 0.0
    # Плавный переход ширины w около s = 0, чтобы alpha и d(alpha)/dz
    # были непрерывны на границе кора (устраняет пик в Psi_z и E_z)
    w = 0.1 * r_jet_cr
    smooth = s/w if s < w else 1.0
    smooth = smooth*smooth*(3.0 - 2.0*smooth)   # smoothstep, C^1
    return smooth * 1.3 * (np.log(s + 1)/c_0)**a * (1 + (np.log(s + 1)/c_0)**6)**((0.33 - a)/6)

@jit(nopython=True)
def B_0(z):
    B_0 = Psi_0/(np.pi*r_core**2) * (1 - alpha(z)/2)/((1 + r_jet(z)**2/r_core**2)**(1-alpha(z)/2) - 1)
    return B_0

@jit(nopython=True)
def Psi(x,y,z):
    rho = norm(x,y,0)
    if (r_jet_cr - r_jet(z)) >= 0:
        Psi = Psi_0 * (rho/r_jet(z))**2
    else:
        Psi = np.pi*B_0(z)*r_core**2/(1-alpha(z)/2) * ((1 + rho**2/r_core**2)**(1 - alpha(z)/2) - 1)
    return Psi

@jit(nopython=True)
def Psi_rho(x,y,z):
    rho = norm(x,y,0)
    Psi_rho = 2*np.pi*B_0(z)*rho*(1+rho**2/r_core**2)**(-alpha(z)/2)
    return Psi_rho

@jit(nopython=True)
def Psi_x(x,y,z):
    rho = norm(x,y,0)
    Psi_x = x/rho * Psi_rho(x,y,z)
    return Psi_x

@jit(nopython=True)
def Psi_y(x,y,z):
    rho = norm(x,y,0)
    Psi_y = y/rho * Psi_rho(x,y,z)
    return Psi_y

#Производная Psi по z - вынесена отдельно, чтобы не считать её по 3 раза в RHS
@jit(nopython=True)
def Psi_z(x,y,z, h=delta):
    f_plus = Psi(x, y, z + h)
    f_minus = Psi(x, y, z - h)
    return (f_plus - f_minus) / (2 * h)

@jit(nopython=True)
def Partial_Derivative(func, x,y,z, var_index, h=delta):
    # Вычисляем значения со смещением
    if var_index == 0:  # производная по x
        f_plus = func(x + h, y, z)
        f_minus = func(x - h, y, z)
    elif var_index == 1:  # производная по y
        f_plus = func(x, y + h, z)
        f_minus = func(x, y - h, z)
    else:  # производная по z
        f_plus = func(x, y, z + h)
        f_minus = func(x, y, z - h)
    # Центральная разность (наиболее точная)
    return (f_plus - f_minus) / (2 * h)

@jit(nopython=True)
def E_x(x,y,z):
    E_x = -Omega/(2*np.pi) * Psi_x(x, y, z)
    return E_x

@jit(nopython=True)
def E_y(x,y,z):
    E_y = -Omega/(2*np.pi) * Psi_y(x, y, z)
    return E_y

@jit(nopython=True)
def E_z(x,y,z):
    E_z = -Omega/(2*np.pi) * Psi_z(x, y, z)
    return E_z

@jit(nopython=True)
def B_p_x(x,y,z):
    rho = norm(x,y,0)
    B_p_x = -1/(2*np.pi*rho) * x/rho * Psi_z(x, y, z)
    return B_p_x

@jit(nopython=True)
def B_phi_x(x,y,z):
    rho = norm(x,y,0)
    B_phi_x = (1+epsilon(x,y,z))*Omega/(2*np.pi) * y/rho * norm(Psi_x(x,y,z), Psi_y(x,y,z), Psi_z(x,y,z))
    return B_phi_x

@jit(nopython=True)
def B_x(x,y,z):
    return B_p_x(x,y,z) + B_phi_x(x,y,z)

@jit(nopython=True)
def B_p_y(x,y,z):
    rho = norm(x,y,0)
    B_p_y = -1/(2*np.pi*rho) * y/rho * Psi_z(x, y, z)
    return B_p_y

@jit(nopython=True)
def B_phi_y(x,y,z):
    rho = norm(x,y,0)
    B_phi_y = -(1+epsilon(x,y,z))*Omega/(2*np.pi) * x/rho * norm(Psi_x(x,y,z), Psi_y(x,y,z), Psi_z(x,y,z))
    return B_phi_y

@jit(nopython=True)
def B_y(x,y,z):
    return B_p_y(x,y,z) + B_phi_y(x,y,z)

@jit(nopython=True)
def B_p_z(x,y,z):
    rho = norm(x,y,0)
    B_p_z = B_0(z) * (1 + rho**2/r_core**2)**(-alpha(z)/2)
    return B_p_z

@jit(nopython=True)
def B_z(x,y,z):
    return B_p_z(x,y,z)

#ЭМ лоренц-инвариант
@jit(nopython=True)
def h(x,y,z):
    B = norm(B_x(x, y, z),B_y(x, y, z),B_z(x, y, z))
    E = norm(E_x(x, y, z),E_y(x, y, z),E_z(x, y, z))
    h = np.sqrt(B**2 - E**2)
    return h

#RHS для solve_ivp: сигнатура (t, X)
@jit(nopython=True)
def f(t, X):
   x = X[0]
   y = X[1]
   z = X[2]
   u_x = X[3]
   u_y = X[4]
   u_z = X[5]
   D = np.sqrt(u_x**2 + u_y**2 + u_z**2 + 1)
   diff_1 = (c/R_L*t_0)*u_x/D
   diff_2 = (c/R_L*t_0)*u_y/D
   diff_3 = (c/R_L*t_0)*u_z/D
   F_x = -(q*h_0/m_e/c*t_0)*(E_x(x, y, z) + B_z(x, y, z)*u_y/D - B_y(x, y, z)*u_z/D)
   F_y = -(q*h_0/m_e/c*t_0)*(E_y(x, y, z) + B_x(x, y, z)*u_z/D - B_z(x, y, z)*u_x/D)
   F_z = -(q*h_0/m_e/c*t_0)*(E_z(x, y, z) + B_y(x, y, z)*u_x/D - B_x(x, y, z)*u_y/D)
   return np.array([diff_1, diff_2, diff_3, F_x, F_y, F_z])

@jit(nopython=True)
def vel(u_x,u_y,u_z):
    D = np.sqrt(u_x**2 + u_y**2 + u_z**2 + 1)
    return [u_x/D, u_y/D, u_z/D]

def Solver_mu_com(mu_0_com):
    #Введём начальные условия
    z_0 = 30
    x_0 = 0.1*z_0
    y_0 = 0
    r_0 = norm(x_0,y_0,z_0)

    t_max = 1*10**(4)  #конечное время в безразмерном виде
    gamma_0_com = 10**3 #лоренц-фактор в сопутствующей СО в начале движения
    #Угол между направлением движения частицы и эл. полем равен 90 градусов

    #Зададим через н.у. компоненты 4-скорости в базисе e,b,n  в сопутствующей СО
    u_0_com = np.sqrt(gamma_0_com**2-1)
    v_0_com = c*u_0_com/np.sqrt(1+u_0_com**2)
    u_e_0_com = 0
    u_b_0_com = u_0_com*mu_0_com
    u_n_0_com = u_0_com*np.sqrt(1-mu_0_com**2)
    #Длины векторов в начальном положении
    r = norm(x_0, y_0, z_0)
    rho = norm(x_0,y_0,0)
    B_p = norm(B_p_x(x_0, y_0, z_0),B_p_y(x_0, y_0, z_0),B_p_z(x_0, y_0, z_0))
    B_phi = norm(B_phi_x(x_0, y_0, z_0),B_phi_y(x_0, y_0, z_0),0)
    B = norm(B_x(x_0, y_0, z_0),B_y(x_0, y_0, z_0),B_z(x_0, y_0, z_0))
    #Получим скорость дрейфа плазмы
    V_0 = c*np.sqrt(1 - 1/Gamma_0**2)
    V_x = c*(E_y(x_0,y_0,z_0)*B_z(x_0,y_0,z_0) - E_z(x_0,y_0,z_0)*B_y(x_0,y_0,z_0))/B**2
    V_y = c*(E_z(x_0,y_0,z_0)*B_x(x_0,y_0,z_0) - E_x(x_0,y_0,z_0)*B_z(x_0,y_0,z_0))/B**2
    V_z = c*(E_x(x_0,y_0,z_0)*B_y(x_0,y_0,z_0) - E_y(x_0,y_0,z_0)*B_x(x_0,y_0,z_0))/B**2
    V_x = V_x * np.sqrt(1 - V_0**2/c**2)/(1 + V_z*V_0/c**2)
    V_y = V_y * np.sqrt(1 - V_0**2/c**2)/(1 + V_z*V_0/c**2)
    V_z = (V_z + V_0)/(1 + V_z*V_0/c**2)
    V = norm(V_x,V_y,V_z) #скорость дрефа в начальном положении
    #Перейдём в лабораторную СО при помощи скорости дрейфа
    u_e_0 = u_e_0_com
    u_b_0 = u_b_0_com
    u_n_0 = 1/np.sqrt(1-V**2/c**2)*(u_n_0_com+V/c*1/np.sqrt(1-v_0_com**2/c**2))
    #Замечание: Следим за тем, что теперь B_phi положительна!!!
    e_x = -z_0/r*x_0/rho
    e_y = -z_0/r*y_0/rho
    e_z = rho/r
    b_x = 1/B*(B_p*x_0/r+B_phi*y_0/rho)
    b_y = 1/B*(B_p*y_0/r-B_phi*x_0/rho)
    b_z = 1/B*B_p*z_0/r
    n_x = e_y*b_z - e_z*b_y
    n_y = e_z*b_x - e_x*b_z
    n_z = e_x*b_y - e_y*b_x
    #Построим матрицу перехода из базиса x,y,z в базис e,b,n
    A = np.array([[e_x, b_x, n_x],
                  [e_y, b_y, n_y],
                  [e_z, b_z, n_z]])
    #Найдём компоненты матрицы перехода из базиса e,b,n в x,y,z
    A_inv = np.linalg.inv(A) #обратная матрица к A
    x_e = A_inv[0,0]
    x_b = A_inv[1,0]
    x_n = A_inv[2,0]
    y_e = A_inv[0,1]
    y_b = A_inv[1,1]
    y_n = A_inv[2,1]
    z_e = A_inv[0,2]
    z_b = A_inv[1,2]
    z_n = A_inv[2,2]
    #Получим компоненты 4-скорости в лабораторной СО в декартовом базисе
    u_x_0 = u_e_0*e_x + u_b_0*b_x + u_n_0*n_x
    u_y_0 = u_e_0*e_y + u_b_0*b_y + u_n_0*n_y
    u_z_0 = u_e_0*e_z + u_b_0*b_z + u_n_0*n_z

    ics = [x_0, y_0, z_0, u_x_0, u_y_0, u_z_0]

    #Событие остановки интегрирования при r = k*r_0.
    #solve_ivp использует сигнатуру f(t, X), совпадающую с нашей f,
    #а событие позволяет не искать вручную точку r = k*r_0 в массиве
    #решения и заодно гарантирует, что mu_com считается ровно на
    #нужном радиусе.
    def event_r(t, X):
        r = norm(X[0], X[1], X[2])
        return r - 100*r_0
    event_r.terminal = True
    event_r.direction = 1

    #Замена odeint на solve_ivp: DOP853 - быстро для нежёстких систем
    solution = solve_ivp(f, [0.0, t_max], ics, method='DOP853',
                         events=event_r, rtol=1e-7, atol=1e-9)
    if not solution.success:
        return np.nan, np.nan, np.nan

    #Событие r = k*r_0 должно было сработать, иначе результат не на том расстоянии
    if len(solution.t_events[0]) == 0:
        return np.nan, np.nan, np.nan

    #Извлекаем скалярное состояние в точке пересечения r = k*r_0.
    #Дальше работаем ТОЛЬКО со скалярами: при скалярных x,y,z numba
    #компилирует Psi (с if на границе кора) без проблем, а при массивах
    #if на массиве не компилируется.
    X_ev = solution.y_events[0][-1]
    x_ev = X_ev[0]
    y_ev = X_ev[1]
    z_ev = X_ev[2]
    rho_ev = norm(x_ev, y_ev, 0) #координата rho в точке выхода на r = k*r_0
    u_x_ev = X_ev[3]
    u_y_ev = X_ev[4]
    u_z_ev = X_ev[5]

    #Длины векторов в целевой точке (скалярные)
    r_t = norm(x_ev, y_ev, z_ev)
    rho_t = rho_ev
    B_p_t = norm(B_p_x(x_ev, y_ev, z_ev),B_p_y(x_ev, y_ev, z_ev),B_p_z(x_ev, y_ev, z_ev))
    B_phi_t = norm(B_phi_x(x_ev, y_ev, z_ev),B_phi_y(x_ev, y_ev, z_ev),0)
    B_t = norm(B_x(x_ev, y_ev, z_ev),B_y(x_ev, y_ev, z_ev),B_z(x_ev, y_ev, z_ev))
    #Длина скорости в лабораторной СО (скалярно, без c*vel):
    #v/c = sqrt(1 - 1/gamma_lab^2), где gamma_lab = sqrt(1 + u^2).
    #Это устраняет необходимость преобразовывать c в массив для
    #поэлементного умножения на list из vel (и, как следствие,
    #UnboundLocalError из-за локальной переменной c).
    gamma_lab_ev = np.sqrt(1 + u_x_ev**2 + u_y_ev**2 + u_z_ev**2)
    v_t = c*np.sqrt(1 - 1/gamma_lab_ev**2)

    #Перейдём в новый (ортонормированный) базис
    #Замечание: Следим за тем, что теперь B_phi положительна!!!
    e_x = -z_ev/r_t*x_ev/rho_t
    e_y = -z_ev/r_t*y_ev/rho_t
    e_z = rho_t/r_t
    b_x = 1/B_t*(B_p_t*x_ev/r_t+B_phi_t*y_ev/rho_t)
    b_y = 1/B_t*(B_p_t*y_ev/r_t-B_phi_t*x_ev/rho_t)
    b_z = 1/B_t*B_p_t*z_ev/r_t
    n_x = e_y*b_z - e_z*b_y
    n_y = e_z*b_x - e_x*b_z
    n_z = e_x*b_y - e_y*b_x

    #Построим матрицу перехода из базиса x,y,z в базис e,b,n
    A = np.array([[e_x, b_x, n_x],
                  [e_y, b_y, n_y],
                  [e_z, b_z, n_z]])
    #Найдём компоненты матрицы перехода из базиса e,b,n в x,y,z
    #Иными словами найдём обратную матрицу A^{-1} к A
    det_A = A[0,0]*A[1,1]*A[2,2] + A[0,1]*A[1,2]*A[2,0] + A[0,2]*A[1,0]*A[2,1] - A[0,2]*A[1,1]*A[2,0] - A[0,1]*A[1,0]*A[2,2] - A[0,0]*A[1,2]*A[2,1]
    A_inv_00 = A[1,1]*A[2,2] - A[1,2]*A[2,1]
    A_inv_01 = A[0,2]*A[2,1] - A[0,1]*A[2,2]
    A_inv_02 = A[0,1]*A[1,2] - A[0,2]*A[1,1]
    A_inv_10 = A[1,2]*A[2,0] - A[1,0]*A[2,2]
    A_inv_11 = A[0,0]*A[2,2] - A[0,2]*A[2,0]
    A_inv_12 = A[0,2]*A[1,0] - A[0,0]*A[1,2]
    A_inv_20 = A[1,0]*A[2,1] - A[1,1]*A[2,0]
    A_inv_21 = A[0,1]*A[2,0] - A[0,0]*A[2,1]
    A_inv_22 = A[0,0]*A[1,1] - A[0,1]*A[1,0]
    A_inv = np.array([[A_inv_00, A_inv_01, A_inv_02],
                  [A_inv_10, A_inv_11, A_inv_12],
                  [A_inv_20, A_inv_21, A_inv_22]]) * 1/det_A
    x_e = A_inv[0,0]
    x_b = A_inv[1,0]
    x_n = A_inv[2,0]
    y_e = A_inv[0,1]
    y_b = A_inv[1,1]
    y_n = A_inv[2,1]
    z_e = A_inv[0,2]
    z_b = A_inv[1,2]
    z_n = A_inv[2,2]

    #Гидродинамическая (дрейфовая) скорость (скалярная)
    V_x = c*(E_y(x_ev,y_ev,z_ev)*B_z(x_ev,y_ev,z_ev) - E_z(x_ev,y_ev,z_ev)*B_y(x_ev,y_ev,z_ev))/B_t**2
    V_y = c*(E_z(x_ev,y_ev,z_ev)*B_x(x_ev,y_ev,z_ev) - E_x(x_ev,y_ev,z_ev)*B_z(x_ev,y_ev,z_ev))/B_t**2
    V_z = c*(E_x(x_ev,y_ev,z_ev)*B_y(x_ev,y_ev,z_ev) - E_y(x_ev,y_ev,z_ev)*B_x(x_ev,y_ev,z_ev))/B_t**2
    V = norm(V_x,V_y,V_z)

    #4-скорость в новом базисе (в целевой точке)
    u_e = x_e*u_x_ev + y_e*u_y_ev + z_e*u_z_ev
    u_b = x_b*u_x_ev + y_b*u_y_ev + z_b*u_z_ev
    u_n = x_n*u_x_ev + y_n*u_y_ev + z_n*u_z_ev

    #Перейдём в сопутствующую (дрейфовую) систему отсчёта
    u_e_new = u_e
    u_b_new = u_b
    u_n_new = 1/np.sqrt(1-V**2/c**2)*(u_n-V/c*1/np.sqrt(1-v_t**2/c**2))
    u_new = norm(u_e_new,u_b_new,u_n_new)

    mu_com = (u_b_new/u_new) #косинус питч-угла в сопутствующей СО
    mu_print = float(mu_com)

    return mu_print, z_ev, rho_ev

if __name__ == '__main__':
    n_proc = int(multiprocessing.cpu_count()*6/8)
    N = 1000 #число инжектируемых частиц
    mu_0_com_min = -1
    mu_0_com_max = 1
    mu_0_com = np.linspace(mu_0_com_min,mu_0_com_max,N) #изотропное распределение по питч-углу

    #Перепишем начальные условия из Решателя для динамического задания величин на рисунке
    z_0 = 30
    x_0 = 0.1*z_0
    y_0 = 0
    z_min = z_0
    rho_min = norm(x_0,y_0,0)
    r_0 = norm(x_0,y_0,z_0) #начальное расстояние, по нему задаётся конечное r = k*r_0

    with multiprocessing.Pool(n_proc) as p:
        results = p.map(Solver_mu_com,mu_0_com)

    #Результаты возвращаются тройками (mu_print, z_ev, rho_ev):
    #z_ev и rho_ev — координаты выхода каждой частицы на сферу r = k*r_0
    mu_print = np.array([r[0] for r in results])
    z_final = np.array([r[1] for r in results])
    rho_final = np.array([r[2] for r in results])

    #Построим распределение частиц по питч-углам в сопутствующей СО
    #Отбрасываем NaN (если интегратор не досчитал частицу до r = k*r_0).
    #Иначе такие частицы молча выпадают из подсчёта (abs(nan - mu_n) < h/2
    #всегда False), а N в знаменателе остаётся прежним, и интеграл
    #распределения оказывается меньше 1. Работаем с N_print = N_valid.
    mask = np.isfinite(mu_print)
    mu_print = mu_print[mask]
    z_final = z_final[mask]
    rho_final = rho_final[mask]
    N_print = len(mu_print)

    #Выведем информацию о координатах z и rho на конечном расстоянии r = k*r_0:
    #распределение по питч-углам считается на сфере этого радиуса, и разные
    #частицы выходят на неё в разных точках, поэтому приводим диапазон
    print(f"Конечное расстояние r = 100*r_0 = {100*r_0:.4f}")
    print(f"z на конечном расстоянии: min = {z_final.min():.4f}, mean = {z_final.mean():.4f}, max = {z_final.max():.4f}")
    print(f"rho на конечном расстоянии: min = {rho_final.min():.4f}, mean = {rho_final.mean():.4f}, max = {rho_final.max():.4f}")

    n = 20 #число разбиений множества определений питч-угла (число столбцов)
    f_0 = 1/2 #начальное равномерное распределение (изотропия в 3D)
    #Линейные границы бинов по mu: mu может быть только в [-1, 1]
    edges = np.linspace(mu_0_com_min, mu_0_com_max, n+1)

    mu_n = np.zeros(n)
    f_mu = np.zeros(n)
    for j in range(n):
        edge_left = edges[j]
        edge_right = edges[j+1]
        mu_n[j] = (edge_left + edge_right)/2 #центр бина
        bin_width = edge_right - edge_left
        for i in range(N_print):
            #Попадание в бин: [edge_left, edge_right),
            #для последнего бина правую границу включаем.
            #Так частицы с mu = ±1 попадают в крайние бины и не теряются.
            if j == n-1:
                in_bin = (mu_print[i] >= edge_left) and (mu_print[i] <= edge_right)
            else:
                in_bin = (mu_print[i] >= edge_left) and (mu_print[i] < edge_right)
            if in_bin:
                #Вес частицы: f_0 * d_mu_0 / bin_width, где d_mu_0 = 2/N_print
                #(шаг равномерной сетки по mu_0). Подставляя f_0 = 1/2,
                #d_mu_0 = 2/N_print, bin_width = 2/n, получаем f_0*n/N_print —
                #та же структура, что и в энергетической задаче.
                f_mu[j] = f_mu[j] + f_0*n/N_print

    #Построим аналитическую функцию распределения по косинусам питч-угла
    rho_mean = rho_final.mean()
    z_mean = z_final.mean()
    mu_com_min = mu_0_com_min
    mu_com_max = mu_0_com_max
    mu_com = np.linspace(mu_com_min,mu_com_max,N)
#    f_com = 1/np.sqrt(h(x_0,y_0,z_0)/h(rho_mean, 0, z_mean) * (1 - mu_com**2) + mu_com**2 * rho_mean**2/rho_min**2)
    f_com = 1/2 * h(x_0,y_0,z_0)/h(rho_mean, 0, z_mean) * rho_min**2/rho_mean**2 * 1/(mu_com**2 + (1-mu_com**2) * h(x_0,y_0,z_0)/h(rho_mean, 0, z_mean) * rho_min**2/rho_mean**2)**(3/2)

    fig, ax = plt.subplots(dpi = 100)
    plt.plot(mu_n,f_mu, label='f($\mu$)',color = 'black', linewidth = 2, marker = 'o', markersize = 4, linestyle = '-')
    plt.plot(mu_com,f_com, color = 'black', linewidth = 2, linestyle = ':')
    plt.xlabel('$\mu \'$', fontsize=15)
    plt.ylabel('$f_{\mu}^{\quad \prime}(\mu \')$', fontsize=15)
    plt.title('$\sigma_{M}=30,\gamma \'=10^{2},z_{st}/R_{L}=30,r_{\perp,st}/R_{L}=3$',fontsize=15)
    plt.legend(fontsize=14)
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.grid(True)

    #Проверим нормировку: интеграл плотности по mu должен быть ≈ 1
    integral_out = np.sum(f_mu * (edges[1:] - edges[:-1]))
    print(f"∫f_mu dμ = {integral_out:.4e} (N_valid/N = {N_print/N:.4f})")

    end_time = time.time()  # время окончания выполнения
    execution_time = end_time - start_time  # вычисляем время выполнения

    print(f"Время выполнения программы: {execution_time} секунд")