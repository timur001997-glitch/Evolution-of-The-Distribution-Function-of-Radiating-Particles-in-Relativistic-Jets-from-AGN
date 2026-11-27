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

K = 10 #число точек вывода

def Solver_gamma_com(gamma_0_com, k_r):
    #Введём начальные условия
    z_0 = 30
    x_0 = 0.1*z_0
    y_0 = 0
    r_0 = norm(x_0,y_0,z_0)

    t_max = 1*10**(3)  #конечное время в безразмерном виде
    mu_0_com = 0.5 ##косинус питч-угла в сопутствующей СО в начале движения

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
    t = np.linspace(0,t_max,K)

    #Событие остановки интегрирования при r = k_r*r_0:
    #позволяет не интегрировать до t_max после достижения цели
    #и убирает зависимость результата от K (числа точек вывода).
    #k_r — параметр, задающий конечное расстояние (2, 3, 4, ...)
    def event_r(t, X):
        r = norm(X[0], X[1], X[2])
        return r - k_r*r_0
    event_r.terminal = True
    event_r.direction = 1

    #Замена odeint на solve_ivp: DOP853 - быстро для нежёстких систем
    solution = solve_ivp(f, [0.0, t_max], ics, method='DOP853',
                         t_eval=t, events=event_r, rtol=1e-7, atol=1e-9)
    if not solution.success:
        return np.nan, np.nan, np.nan

    #Событие r = k_r*r_0 должно было сработать, иначе результат не на том расстоянии
    if len(solution.t_events[0]) == 0:
        return np.nan, np.nan, np.nan

    X_ev = solution.y_events[0][-1]
    t_ev = solution.t_events[0][-1]
    x_ev = X_ev[0]
    y_ev = X_ev[1]
    z_ev = X_ev[2]
    u_x_ev = X_ev[3]
    u_y_ev = X_ev[4]
    u_z_ev = X_ev[5]
    rho_ev = norm(x_ev, y_ev, 0) #координата rho в точке выхода на r = k_r*r_0

    #Усреднение gamma_com по гиро-фазе.
    #Мгновенный gamma_com в точке r = k_r*r_0 зависит от гиро-фазы частицы
    #в этот момент: u_n осциллирует, а с ним осциллирует и gamma_com.
    #Для низких gamma_0_com частица успевает сделать тысячи оборотов до
    #пересечения r = k_r*r_0, поэтому фаза в точке пересечения быстро и
    #немонотонно меняется с gamma_0_com — отсюда осцилляции gamma_print,
    #хотя уравнения гладкие. Усредняем gamma_com по гиро-фазе:
    #   - если гиро-период много меньше времени полёта — по одному
    #     полному гиро-периоду (для низких энергий);
    #   - если гиро-период сравним или больше времени полёта — по малому
    #     окну вблизи события, в пределах которого поля и фаза почти не
    #     меняются, поэтому усреднение ≈ мгновенное значение (для высоких
    #     энергий). Это даёт гладкую зависимость gamma_print от gamma_0_com
    #     без сдвига среднего значения распределения.
    B_ev = norm(B_x(x_ev,y_ev,z_ev), B_y(x_ev,y_ev,z_ev), B_z(x_ev,y_ev,z_ev))
    gamma_lab_ev = np.sqrt(1 + u_x_ev**2 + u_y_ev**2 + u_z_ev**2)
    omega_c_ev = (q*h_0/m_e/c*t_0) * B_ev / gamma_lab_ev
    T_gyro_ev = 2*np.pi / omega_c_ev
    T_avg = min(T_gyro_ev, 0.1 * t_ev)

    K_ext = 50
    t_ext = np.linspace(0, T_avg, K_ext)
    ics_ext = [x_ev, y_ev, z_ev, u_x_ev, u_y_ev, u_z_ev]
    solution_ext = solve_ivp(f, [0.0, T_avg], ics_ext, method='DOP853',
                             t_eval=t_ext, rtol=1e-7, atol=1e-9)
    if not solution_ext.success:
        return np.nan, np.nan, np.nan

    #Вычисляем gamma_com в каждой точке окна и усредняем
    gamma_com_sum = 0.0
    for kk in range(K_ext):
        x_t = solution_ext.y[0, kk]
        y_t = solution_ext.y[1, kk]
        z_t = solution_ext.y[2, kk]
        u_x_t = solution_ext.y[3, kk]
        u_y_t = solution_ext.y[4, kk]
        u_z_t = solution_ext.y[5, kk]

        v_t = c*np.array(vel(u_x_t,u_y_t,u_z_t))

        #Длины векторов в текущей точке (скалярные)
        r_t = norm(x_t, y_t, z_t)
        rho_t = norm(x_t,y_t,0)
        B_p_t = norm(B_p_x(x_t, y_t, z_t),B_p_y(x_t, y_t, z_t),B_p_z(x_t, y_t, z_t))
        B_phi_t = norm(B_phi_x(x_t, y_t, z_t),B_phi_y(x_t, y_t, z_t),0)
        B_t = norm(B_x(x_t, y_t, z_t),B_y(x_t, y_t, z_t),B_z(x_t, y_t, z_t))
        v_t = norm(v_t[0],v_t[1],v_t[2])

        #Перейдём в новый (ортонормированный) базис
        e_x = -z_t/r_t*x_t/rho_t
        e_y = -z_t/r_t*y_t/rho_t
        e_z = rho_t/r_t
        b_x = 1/B_t*(B_p_t*x_t/r_t+B_phi_t*y_t/rho_t)
        b_y = 1/B_t*(B_p_t*y_t/r_t-B_phi_t*x_t/rho_t)
        b_z = 1/B_t*B_p_t*z_t/r_t
        n_x = e_y*b_z - e_z*b_y
        n_y = e_z*b_x - e_x*b_z
        n_z = e_x*b_y - e_y*b_x

        #Матрица перехода (обращение через явные кофакторы)
        A = np.array([[e_x, b_x, n_x],
                      [e_y, b_y, n_y],
                      [e_z, b_z, n_z]])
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

        #Гидродинамическая (дрейфовая) скорость в текущей точке (скалярная)
        V_x = c*(E_y(x_t,y_t,z_t)*B_z(x_t,y_t,z_t) - E_z(x_t,y_t,z_t)*B_y(x_t,y_t,z_t))/B_t**2
        V_y = c*(E_z(x_t,y_t,z_t)*B_x(x_t,y_t,z_t) - E_x(x_t,y_t,z_t)*B_z(x_t,y_t,z_t))/B_t**2
        V_z = c*(E_x(x_t,y_t,z_t)*B_y(x_t,y_t,z_t) - E_y(x_t,y_t,z_t)*B_x(x_t,y_t,z_t))/B_t**2
        V = norm(V_x,V_y,V_z)

        #4-скорость в новом базисе
        u_e = x_e*u_x_t + y_e*u_y_t + z_e*u_z_t
        u_b = x_b*u_x_t + y_b*u_y_t + z_b*u_z_t
        u_n = x_n*u_x_t + y_n*u_y_t + z_n*u_z_t

        #Перейдём в сопутствующую (дрейфовую) систему отсчёта
        u_e_new = u_e
        u_b_new = u_b
        u_n_new = 1/np.sqrt(1-V**2/c**2)*(u_n-V/c*1/np.sqrt(1-v_t**2/c**2))
        u_new = norm(u_e_new,u_b_new,u_n_new)

        gamma_com_sum = gamma_com_sum + np.sqrt(u_new**2+1)

    gamma_com = gamma_com_sum / K_ext
    gamma_print = gamma_com

    return gamma_print, z_ev, rho_ev

if __name__ == '__main__':
    n_proc = int(multiprocessing.cpu_count()*6/8)
    N = 100 #число инжектируемых частиц
    gamma_0_com_min = 100
    gamma_0_com_max = 100000
    p = 2.5 #показатель спектра
    K_e = (p-1)/(gamma_0_com_min**(1-p) - gamma_0_com_max**(1-p)) #нормировочная константа

    #Зададим несколько конечных расстояний в единицах r_0: для каждого из
    #них решаются те же уравнения движения с тем же mu_0_com, но событие
    #event_r срабатывает на своём радиусе r = k_r*r_0
    k_r_array = np.array([3, 10, 30])
    colors = ['blue', 'green', 'red'] #цвета для каждого k_r

    #Перепишем начальные условия из Решателя для динамического задания величин на рисунке
    z_0 = 30
    x_0 = 0.1*z_0
    y_0 = 0
    z_min = z_0
    rho_min = norm(x_0,y_0,0)
    r_0 = norm(x_0,y_0,z_0) #начальное расстояние, по нему задаётся конечное r = k_r*r_0
    mu_0_com = 0.5 ##косинус питч-угла в сопутствующей СО в начале движения

    #Логарифмическая сетка по начальным лоренц-факторам:
    #частицы равномерно распределены по log10(gamma_0_com),
    #а не по самой gamma_0_com (иначе лог-бины на малых gamma
    #получают лишь 2-3 частицы и шумят на 60%)
    log_gamma_0_min = np.log10(gamma_0_com_min)
    log_gamma_0_max = np.log10(gamma_0_com_max)
    log_gamma_0_com = np.linspace(log_gamma_0_min, log_gamma_0_max, N)
    gamma_0_com = 10**log_gamma_0_com

    #Задачи для multiprocessing: для каждого k_r и каждой начальной
    #энергии — своя задача (gamma_0_com, k_r). starmap позволяет
    #передавать два аргумента в Solver_gamma_com.
    tasks = [(g, k_r) for k_r in k_r_array for g in gamma_0_com]
    with multiprocessing.Pool(n_proc) as pp:
        results = pp.starmap(Solver_gamma_com, tasks)

    #Накопители для каждого k_r: массивы для построения графика и
    #аналитической кривой
    all_gamma_n_print = []
    all_f_print = []
    all_gamma_com_analytic = []
    all_f_analytic = []

    #Объёмный элемент для лог-равномерного сэмпла (общий для всех k_r)
    dlog_gamma_0 = (log_gamma_0_max - log_gamma_0_min)/(N - 1)

    n = 20 #число разбиений множества определений питч-угла (число столбцов)

    for idx_k, k_r in enumerate(k_r_array):
        block = results[idx_k*N : (idx_k+1)*N]

        #Результаты возвращаются тройками (gamma_print, z_ev, rho_ev):
        #z_ev и rho_ev — координаты выхода каждой частицы на сферу r = k_r*r_0
        gamma_print = np.array([r[0] for r in block])
        z_final = np.array([r[1] for r in block])
        rho_final = np.array([r[2] for r in block])
        #Отбрасываем NaN (если интегратор где-то не досчитал)
        mask = np.isfinite(gamma_print)
        gamma_print = gamma_print[mask]
        z_final = z_final[mask]
        rho_final = rho_final[mask]
        gamma_0_com_masked = gamma_0_com[mask]
        f_0 = K_e * gamma_0_com_masked**(-p) #начальная функция распределения
        N_print = len(gamma_print)

        #Выведем информацию о координатах z и rho на конечном расстоянии r = k_r*r_0:
        #распределение по энергиям считается на сфере этого радиуса, и разные
        #частицы выходят на неё в разных точках, поэтому приводим диапазон
        print(f"k_r = {k_r}:")
        print(f"  Конечное расстояние r = {k_r}*r_0 = {k_r*r_0:.4f}")
        print(f"  z на конечном расстоянии: min = {z_final.min():.4f}, mean = {z_final.mean():.4f}, max = {z_final.max():.4f}")
        print(f"  rho на конечном расстоянии: min = {rho_final.min():.4f}, mean = {rho_final.mean():.4f}, max = {rho_final.max():.4f}")

        #Диапазон бинов берём из ВЫХОДНЫХ значений gamma_com, а не из начальных
        gamma_out_min = gamma_print.min()
        gamma_out_max = gamma_print.max()
        #Логарифмические бины: равномерные по log(gamma)
        edges = np.geomspace(gamma_out_min, gamma_out_max, n+1)

        gamma_n = np.zeros(n)
        f_gamma = np.zeros(n)
        for j in range(n):
            edge_left = edges[j]
            edge_right = edges[j+1]
            gamma_n[j] = np.sqrt(edge_left*edge_right) #геометрический центр бина
            bin_width = edge_right - edge_left
            for i in range(N_print):
                #Попадание в бин: [edge_left, edge_right),
                #для последнего бина правую границу включаем
                if j == n-1:
                    in_bin = (gamma_print[i] >= edge_left) and (gamma_print[i] <= edge_right)
                else:
                    in_bin = (gamma_print[i] >= edge_left) and (gamma_print[i] < edge_right)
                if in_bin:
                    dgamma_0_i = gamma_0_com_masked[i] * np.log(10) * dlog_gamma_0
                    f_gamma[j] = f_gamma[j] + f_0[i]*dgamma_0_i/bin_width

        gamma_n_print = []
        f_print = []
        for i in range(n):
            if f_gamma[i] != 0:
                gamma_n_print = np.append(gamma_n_print,gamma_n[i])
                f_print = np.append(f_print,f_gamma[i])

        #Достроим график до краёв диапазона [gamma_out_min, gamma_out_max]:
        #продолжаем распределение на края линейной экстраполяцией в лог-лог
        #по двум крайним центрам бинов. Это включает минимальный и максимальный
        #Лоренц-факторы в графическое представление распределения, не давая
        #изломов на краях (наклон на краю совпадает с наклоном прилегающих бинов).
        if len(gamma_n_print) >= 2:
            log_gamma_n = np.log(gamma_n_print)
            log_f = np.log(f_print)
            #Левая экстраполяция к gamma_out_min
            if gamma_n_print[0] > gamma_out_min:
                slope_left = (log_f[1] - log_f[0]) / (log_gamma_n[1] - log_gamma_n[0])
                log_f_left = log_f[0] + slope_left * (np.log(gamma_out_min) - log_gamma_n[0])
                gamma_n_print = np.insert(gamma_n_print, 0, gamma_out_min)
                f_print = np.insert(f_print, 0, np.exp(log_f_left))
            #Правая экстраполяция к gamma_out_max
            if gamma_n_print[-1] < gamma_out_max:
                slope_right = (log_f[-1] - log_f[-2]) / (log_gamma_n[-1] - log_gamma_n[-2])
                log_f_right = log_f[-1] + slope_right * (np.log(gamma_out_max) - log_gamma_n[-1])
                gamma_n_print = np.append(gamma_n_print, gamma_out_max)
                f_print = np.append(f_print, np.exp(log_f_right))

        #Добавляем нулевые элементы на краях массива, чтобы при построении
        #в лог-лог масштабе линия падала вертикально до нижней границы графика
        #на минимальном и максимальном Лоренц-факторах. Это визуально
        #замыкает распределение на краях.
        gamma_n_print = np.insert(gamma_n_print, 0, gamma_out_min)
        f_print = np.insert(f_print, 0, 0)
        gamma_n_print = np.append(gamma_n_print, gamma_out_max)
        f_print = np.append(f_print, 0)

        all_gamma_n_print.append(gamma_n_print)
        all_f_print.append(f_print)

        #Построим аналитическую функцию распределения по Лоренц-факторам
        #для данного k_r. Средние z и rho — свои для каждого k_r,
        #поскольку частицы выходят на разные сферы
        rho_mean = rho_final.mean()
        z_mean = z_final.mean()
        mu_0_com = 0.5
        DD = np.sqrt(h(rho_mean, 0, z_mean)/h(x_0,y_0,z_0) * (1 - mu_0_com**2) + mu_0_com**2 * rho_min**2/rho_mean**2)
        gamma_com_min = DD * gamma_0_com_min
        gamma_com_max = DD * gamma_0_com_max
        gamma_com_anal = np.linspace(gamma_com_min, gamma_com_max, N)
        A_com = (p-1)/(gamma_com_min**(1-p) - gamma_com_max**(1-p))
        f_com = A_com * gamma_com_anal**(-p)

        all_gamma_com_analytic.append(gamma_com_anal)
        all_f_analytic.append(f_com)

        integral_in  = np.sum(f_0 * gamma_0_com_masked * np.log(10) * dlog_gamma_0)
        integral_out = np.sum(f_gamma * (edges[1:] - edges[:-1]))
        print(f"  ∫f_0 dγ = {integral_in:.4e},  ∫f_gamma dγ = {integral_out:.4e}")

    #Начальное распределение (одно и то же для всех k_r):
    #строим по полному массиву gamma_0_com без маски, т.к. это теоретическая
    #кривая, и добавляем нулевые элементы на краях для вертикальных линий
    f_0_full = K_e * gamma_0_com**(-p)
    gamma_0_com_plot = np.insert(gamma_0_com, 0, gamma_0_com_min)
    f_0_plot = np.insert(f_0_full, 0, 0)
    gamma_0_com_plot = np.append(gamma_0_com_plot, gamma_0_com_max)
    f_0_plot = np.append(f_0_plot, 0)

    fig, ax = plt.subplots(dpi = 100)
    plt.loglog(gamma_0_com_plot,f_0_plot, color = 'black', linewidth = 2, linestyle = '-', label='$r/r_{inj} = 1$')

    for idx_k, k_r in enumerate(k_r_array):
        #Сплошная линия — численно найденное распределение для данного k_r
        plt.loglog(all_gamma_n_print[idx_k], all_f_print[idx_k],
                   color = colors[idx_k], linewidth = 2,
                   label = f'$r/r_{{inj}} = {k_r}$', linestyle = '-')
        #Пунктирная линия — аналитическая функция для того же k_r.
        #Подпись 'analytic' добавляем только для первого k_r, чтобы не
        #дублировать её трижды; цвет пунктира соответствует цвету
        #соответствующей сплошной кривой.
        if idx_k == 0:
            plt.loglog(all_gamma_com_analytic[idx_k], all_f_analytic[idx_k],
                       color = 'black', linewidth = 2, linestyle = ':')
        else:
            plt.loglog(all_gamma_com_analytic[idx_k], all_f_analytic[idx_k],
                       color = 'black', linewidth = 2, linestyle = ':')

    plt.xlabel('$\gamma \'$', fontsize=15)
    plt.ylabel('$f_{\gamma}^{\quad \prime} (\gamma \')$', fontsize=15)
    plt.title(f'$\\sigma_{{M}}={sigma_M}$, $z_{{inj}}/R_{{L}}={z_min:g}$, $r_{{\\perp,inj}}/R_{{L}}={rho_min:g}$, $\mu_{{inj}}={mu_0_com:g}$',fontsize=15)
    plt.legend(fontsize=12, ncol=2)
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.grid(True)

    end_time = time.time()  # время окончания выполнения
    execution_time = end_time - start_time  # вычисляем время выполнения

    print(f"Время выполнения программы: {execution_time} секунд")