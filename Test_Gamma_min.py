import numpy as np
from scipy.integrate import odeint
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

#epsilon = 1/sigma_M**2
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

#Введём начальные условия
x_0 = 3
y_0 = 0
z_0 = 30

t_max = 300 #конечное время в безразмерном виде
N = 100 #число инжектируемых частиц с различными питч-углами
mu_0_com = np.linspace(-1,1,N) #изотропное распределение по питч-углу в сопутствующей СО
gamma_0_com = 100 #лоренц-фактор в сопутствующей СО в начале движения
#Угол между направлением движения частицы и эл. полем равен 90 градусов

r_print = np.array([norm(x_0,y_0,z_0),60,100,200,300])
mu_print = np.array([0.5,0.7,0.4,0.1])
N_r = len(r_print) #исследуемое (заданное) число точек в пространстве
#N_mu = len(mu_print)
N_mu = 1
Gamma_com_print_1 = np.zeros(N_r)
Gamma_com_print_2 = np.zeros(N_r)
Gamma_com_print_3 = np.zeros(N_r)
Gamma_com_print_4 = np.zeros(N_r)

for l_mu in range(N_mu):
        r_print = np.array([norm(x_0,y_0,z_0),60,100,200,300])
        for j in range(N):
    
            #Зададим через н.у. компоненты 4-скорости в базисе e,b,n  в сопутствующей СО
            u_0_com = np.sqrt(gamma_0_com**2-1)
            v_0_com = c*u_0_com/np.sqrt(1+u_0_com**2)
            u_e_0_com = 0
            u_b_0_com = u_0_com*mu_0_com[j]
            u_n_0_com = u_0_com*np.sqrt(1-mu_0_com[j]**2)
            #Длины векторов в начальном положении
            r = norm(x_0, y_0, z_0)
            rho = norm(x_0,y_0,0)
            B_p = norm(B_p_x(x_0, y_0, z_0),B_p_y(x_0, y_0, z_0),B_p_z(x_0, y_0, z_0))
            B_phi = norm(B_phi_x(x_0, y_0, z_0),B_phi_y(x_0, y_0, z_0),0)
            B = norm(B_x(x_0, y_0, z_0),B_y(x_0, y_0, z_0),B_z(x_0, y_0, z_0))
            E = norm(E_x(x_0, y_0, z_0),E_y(x_0, y_0, z_0),E_z(x_0, y_0, z_0))
            #Получим скорость дрейфа плазмы
            V_x = c*(E_y(x_0,y_0,z_0)*B_z(x_0,y_0,z_0) - E_z(x_0,y_0,z_0)*B_y(x_0,y_0,z_0))/B**2
            V_y = c*(E_z(x_0,y_0,z_0)*B_x(x_0,y_0,z_0) - E_x(x_0,y_0,z_0)*B_z(x_0,y_0,z_0))/B**2
            V_z = c*(E_x(x_0,y_0,z_0)*B_y(x_0,y_0,z_0) - E_y(x_0,y_0,z_0)*B_x(x_0,y_0,z_0))/B**2
            V = norm(V_x,V_y,V_z) #скорость дрефа в начальном положении
            #Перейдём в лабораторную СО при помощи скорости дрейфа
            u_e_0 = u_e_0_com
            u_b_0 = u_b_0_com
            u_n_0 = 1/np.sqrt(1-V**2/c**2)*(u_n_0_com+V/c*1/np.sqrt(1-v_0_com**2/c**2))
            #Получим компоненты 4-скорости в лабораторной СО в декартовом базисе
            e_x = z_0/r*x_0/rho
            e_y = z_0/r*y_0/rho
            e_z = -rho/r
            b_x = 1/B*(B_p*x_0/r-B_phi*y_0/rho)
            b_y = 1/B*(B_p*y_0/r+B_phi*x_0/rho)
            b_z = 1/B*B_p*z_0/r
            n_x = e_y*b_z - e_z*b_y
            n_y = e_z*b_x - e_x*b_z
            n_z = e_x*b_y - e_y*b_x
            u_x_0 = u_e_0*e_x + u_b_0*b_x + u_n_0*n_x
            u_y_0 = u_e_0*e_y + u_b_0*b_y + u_n_0*n_y
            u_z_0 = u_e_0*e_z + u_b_0*b_z + u_n_0*n_z
            u_0 = norm(u_x_0,u_y_0,u_z_0)
            gamma_0 = np.sqrt(u_0**2+1) #начальный лоренц-фактор в лабораторной СО
            
            ics=[x_0, y_0, z_0, u_x_0, u_y_0, u_z_0]
            K = 100000 #число точек интегрирования
            t = np.linspace(0,t_max,K)
            
            solution = odeint(f, ics, t)
            x = solution[:,0]
            y = solution[:,1]
            z = solution[:,2]
            u_x = solution[:,3]
            u_y = solution[:,4]
            u_z = solution[:,5]
            
            c = np.array(c,float)
            
            v = c*vel(u_x,u_y,u_z)
            
            #Длины векторов
            r = norm(x, y, z)
            rho = norm(x,y,0)
            B_p = norm(B_p_x(x, y, z),B_p_y(x, y, z),B_p_z(x, y, z))
            B_phi = norm(B_phi_x(x, y, z),B_phi_y(x, y, z),0)
            B = norm(B_x(x, y, z),B_y(x, y, z),B_z(x, y, z))
            E = norm(E_x(x, y, z),E_y(x, y, z),E_z(x, y, z))
            v = norm(v[0],v[1],v[2])
            
            #Перейдём в новый базис
            e_x = z/r*x/rho
            e_y = z/r*y/rho
            e_z = -rho/r
            b_x = 1/B*(B_p*x/r-B_phi*y/rho)
            b_y = 1/B*(B_p*y/r+B_phi*x/rho)
            b_z = 1/B*B_p*z/r
            n_x = e_y*b_z - e_z*b_y
            n_y = e_z*b_x - e_x*b_z
            n_z = e_x*b_y - e_y*b_x
            
            #Гидродинамическая (дрейфовая) скорость
            V_x = c*(E_y(x,y,z)*B_z(x,y,z) - E_z(x,y,z)*B_y(x,y,z))/B**2
            V_y = c*(E_z(x,y,z)*B_x(x,y,z) - E_x(x,y,z)*B_z(x,y,z))/B**2
            V_z = c*(E_x(x,y,z)*B_y(x,y,z) - E_y(x,y,z)*B_x(x,y,z))/B**2
            V = norm(V_x,V_y,V_z)
            
            E_new = 0
            B_new = 1/np.sqrt(1-V**2/c**2)*(B-V/c*E)
            
            u_e = e_x*u_x + e_y*u_y + e_z*u_z
            u_b = b_x*u_x + b_y*u_y + b_z*u_z
            u_n = n_x*u_x + n_y*u_y + n_z*u_z
            uu = norm(u_e,u_b,u_n)
            
            u_e_new = u_e
            u_b_new = u_b
            u_n_new = 1/np.sqrt(1-V**2/c**2)*(u_n-V/c*1/np.sqrt(1-v**2/c**2))
            u_new = norm(u_e_new,u_b_new,u_n_new)
            
            mu = (u_b/uu) #косинус питч-угла в лабораторной СО
            gamma = np.sqrt(uu**2+1) #лоренц-фактор в лабораторной СО
            
            mu_com = (u_b_new/u_new) #косинус питч-угла в сопутствующей СО
            gamma_com = np.sqrt(u_new**2+1) #лоренц-фактор в сопутствующей СО   
            
            for kk in range(K):
                for l_r in range(N_r):
                    if abs(r[kk] - r_print[l_r]) <= delta*10 and abs(mu_com[kk] - mu_print[l_mu]) <= delta*10:
                        print(r[kk])
                        print(mu_com[kk])
                        if l_mu == 0:
                            Gamma_com_print_1[l_r] = gamma_com[kk]
                        if l_mu == 1:
                            Gamma_com_print_2[l_r] = gamma_com[kk]
                        if l_mu == 2:
                            Gamma_com_print_3[l_r] = gamma_com[kk]
                        if l_mu == 3:
                            Gamma_com_print_4[l_r] = gamma_com[kk]
                        r_print[l_r] = 0
                        print(r_print)

fig, ax = plt.subplots(dpi = 100)
for l_mu in range(N_mu):
    if l_mu == 0:
        plt.loglog(r_print,Gamma_com_print_1, color = 'red', linewidth = 2, marker='o', linestyle='-', label = '$\mu\' = 1.0$')
    if l_mu == 1:
        plt.loglog(r_print,Gamma_com_print_2, color = 'green', linewidth = 2, marker='o', linestyle='-', label = '$\mu\' = 0.7$')
    if l_mu == 2:
        plt.loglog(r_print,Gamma_com_print_3, color = 'blue', linewidth = 2, marker='o', linestyle='-', label = '$\mu\' = 0.4$')
    if l_mu == 3:
        plt.loglog(r_print,Gamma_com_print_4, color = 'orange', linewidth = 2, marker='o', linestyle='-', label = '$\mu\' = 0.1$')   
#plt.loglog(r_print,Gamma_min_prev, color = 'black', linewidth = 2,linestyle = '--') 
x_ticks = [30,60,100,200,300]
x_labels = [30,60,100,200,300]
plt.xticks(x_ticks,x_labels)
plt.title('$\sigma_{M}=300,\Gamma_{0}=1.01,z_{st}/R_{L}=30,r_{\perp,st}/R_{L}=3$',fontsize=15)
plt.xlabel('$r/R_{L}$', fontsize=15)
plt.ylabel('$\Gamma_{min} \\ (\mu \', r)$', fontsize=15)
plt.tick_params(axis='both', which='major', labelsize=14)
plt.legend(fontsize=12)
plt.grid(True)

end_time = time.time()  # время окончания выполнения
execution_time = end_time - start_time  # вычисляем время выполнения

print(f"Время выполнения программы: {execution_time} секунд")