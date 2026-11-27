# Research
High-Rate State Estimation on Resource-Constrained Platforms: An Analytical 4-State EKF Design

## Java dashboard

The EKF comparison dashboard and its standard and optimized filters run on Java 17 or newer. The implementation uses only the JDK, including its built-in `jdk.httpserver` module; no Maven or third-party Java dependencies are required.

From the repository root, start the dashboard with:

```powershell
.\run-java.ps1
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). To use another local port, pass it as a script parameter, for example `.\run-java.ps1 -Port 8766`. Run the Java regression suite with:

```powershell
.\run-java.ps1 -Test
```

The existing Python simulation and visualizer still use the Python filter modules. Those tools have not been migrated and retain their Python package requirements; the Java dashboard does not require Python.
