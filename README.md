# 2D CFD Modeling of Nocturnal Bird Migration Corridors
**Course:** ENGR4576/5576 – Computational Fluid Dynamics  
**GitHub Repository:** [EAMjavierescuela185/bird-migration-cfd](https://github.com/EAMjavierescuela185/bird-migration-cfd)

---

## 1. The Problem Statement
Large-scale nocturnal bird migration behaves like an active fluid continuum advected by atmospheric winds and guided by geographic boundaries. Inspired by BirdCast regional migration radar forecasts, this project develops a modular 2D CFD solver in Python to model the evolution of nocturnal bird migration density $\rho(x, y, t)$ across a $400\text{ km} \times 400\text{ km}$ Mid-Atlantic flyway covering Eastern Pennsylvania, New Jersey, Delaware, and Maryland. The model investigates how synoptic wind direction, coastline avoidance, mountain-ridge channeling, and dawn landing behavior interact to form high-density migratory bottlenecks.

---

## 2. Method of Solution
Bird migration density $\rho(x, y, t)$ [$\text{birds/km}^2$] is governed by the 2D unsteady Advection-Diffusion-Reaction (ADR) equation:

$$\frac{\partial \rho}{\partial t} + \frac{\partial (u_{\text{eff}} \rho)}{\partial x} + \frac{\partial (v_{\text{eff}} \rho)}{\partial y} = D \left( \frac{\partial^2 \rho}{\partial x^2} + \frac{\partial^2 \rho}{\partial y^2} \right) + S(x, y, t)$$

where $\vec{V}_{\text{eff}} = \vec{V}_{\text{bird}} + \alpha \vec{V}_{\text{wind}} + \vec{V}_{\text{coast}} + \vec{V}_{\text{ridge}}$.

* **Effective Velocity Field ($\vec{V}_{\text{eff}}$):** Combines a NEXRAD-calibrated southwest autumn flight heading ($36.0\text{ km/hr}$ at $222^\circ$) with partial wind drift ($\alpha = 0.55\text{–}0.75$), shoreline repulsion along the Atlantic Ocean and Chesapeake Bay (forming the Delmarva Peninsula funnel), and topographic channeling along the Appalachian/Kittatinny Ridge.
* **Spatial Discretization *(Week 6)*:** Solved on a uniform 2D Cartesian mesh using first-order upwind differencing (flux splitting based on local velocity signs) for convective terms to eliminate dispersion oscillations and maintain $\rho \ge 0$, paired with second-order central differencing for flock dispersion ($D = 8.0\text{ km}^2/\text{hr}$).
* **Boundary & Source Conditions:** A time-varying Dirichlet inflow boundary at the northern edge ($y = 400\text{ km}$) models migrants entering from NY and New England overnight ($t \le 5.5\text{ hr}$), zero-gradient Neumann conditions govern outflow boundaries, and a dawn landing sink term ($S < 0$ for $t \ge 6.5\text{ hr}$) depletes airborne density exclusively over land.
* **Time Integration & Stability *(Week 6)*:** Integrated explicitly using the 4-stage Runge-Kutta (RK4) method with adaptive time steps bounded by the 2D advection-diffusion CFL stability criterion ($\text{CFL} = 0.8$).
* **Numerical Verification & Real-World Validation *(Weeks 6–8)*:** Verified through a 3-grid convergence study ($50\times 50$, $100\times 100$, and $150\times 150$ nodes) with Richardson extrapolation and an RK4 CFL stability sweep, and validated against empirical KDIX/KDOX NEXRAD radar and Cape May Bird Observatory benchmarks.

---

## 3. Code Architecture
* **`domain.py`:** Builds the $400\text{ km} \times 400\text{ km}$ Mid-Atlantic coastline and Chesapeake Bay masks, Appalachian ridge profile, bounded effective velocity field, and sunset stopover initial conditions.
* **`solver.py`:** Evaluates the 2D upwind advection and central diffusion spatial residual, enforces northern inflow and open outflow boundary conditions, applies the land-only dawn settlement sink, and marches in time via RK4.
* **`main.py`:** Runs the weather scenario comparison, Week 8 grid convergence study, Week 6 CFL stability sweep, and full validation suite (`fig1`–`fig4`).
* **`validation.py`:** Benchmarks simulated nocturnal traffic curves, ground speeds, track headings, and coastal concentration ratios against empirical Mid-Atlantic radar and Cape May data.

---

## 4. Simulation Results & CFD Verification

### Domain Geography & 9-Hour Nocturnal Evolution
![Domain Verification](step1_domain_verification.png)
*Figure 1: Mid-Atlantic domain geography, dusk takeoff stopover pulses (left), and bounded effective migration velocity field (right).*

![9-Hour Migration Evolution](step2_migration_evolution.png)
*Figure 2: Spatiotemporal evolution of nocturnal bird migration density over a 9-hour cycle (3-hour frames).*

### Weather Scenario Comparison & Diagnostics
![Weather Scenarios](fig1_weather_scenarios.png)
*Figure 3: Weather impact on nocturnal migration corridors at t = 6.0 hr comparing Scenario A (NW Tailwinds) and Scenario B (Westerly Crosswind coastal funneling onto the Delmarva Peninsula).*

![Migration Diagnostics](fig2_migration_diagnostics.png)
*Figure 4: Quantitative time-series of total airborne migrants over the region (left) and peak flyway concentration vs. time (right).*

Under favorable NW tailwinds (Scenario A), peak density diffuses smoothly from $134\text{ birds/km}^2$ down to $\sim 75\text{ birds/km}^2$ prior to dawn as flocks disperse evenly across Pennsylvania. Under strong westerly crosswinds (Scenario B), birds are advected toward the Atlantic shoreline and bottleneck onto the **Delmarva Peninsula**, increasing peak concentration to **$\sim 192\text{ birds/km}^2$** before dawn landing depletes airborne density over land.

### Numerical Verification (Week 6 & Week 8)
![CFD Verification](fig3_cfd_verification.png)
*Figure 5: Week 8 grid convergence cross-section at y = 200 km (left) and Week 6 RK4 CFL stability limit test showing stable trajectories (CFL = 0.5, 0.9) vs. unstable blow-up (CFL = 2.3) (right).*

| Test Case / Resolution | Grid Spacing $\Delta x$ | Key Physical / Numerical Observation |
| :--- | :---: | :--- |
| **Coarse Grid ($50\times 50$)** | $8.16\text{ km}$ | Higher numerical dissipation smears corridor peak |
| **Medium Grid ($100\times 100$)** | $4.04\text{ km}$ | Resolves Appalachian ridge & Delmarva bottleneck |
| **Fine Grid ($150\times 150$)** | $2.68\text{ km}$ | Monotone peak convergence toward continuum limit |

---

## 5. Real-World Radar & Ecological Validation
![Real-World Validation](fig4_real_world_validation.png)
*Figure 6: Comparison of 2D CFD output against KDIX/KDOX NEXRAD nocturnal radar traffic profile (left) and Mid-Atlantic kinematic & Cape May coastal funneling benchmarks (right).*

| Validation Metric | Simulated (2D CFD) | Real-World Benchmark | Reference Source |
| :--- | :---: | :---: | :--- |
| **Nocturnal Traffic Curve Fit** | $R^2 = 0.986$, $\text{RMSE} = 0.033$ | Normalized hourly traffic | KDIX / KDOX NEXRAD Radar |
| **Mean Ground Speed over Land** | $47.4\text{ km/hr}$ | $41.5 \pm 6.5\text{ km/hr}$ | Mid-Atlantic Autumn Radar |
| **Mean Migration Track Heading** | $224.5^\circ$ | $222.0^\circ \pm 10.0^\circ$ | BirdCast Regional Track Mean |
| **Westerly Coastal Amplification** | $2.50\times$ | $2.3\times \pm 0.5\times$ | Cape May / Delmarva Observations |

---

## How to Run Locally
```bash
pip install -r requirements.txt
python solver.py       # Generates step2_migration_evolution.png
python main.py         # Runs scenarios, verification, validation & saves fig1–fig4
python validation.py   # Runs standalone NEXRAD & Cape May benchmark comparison
```