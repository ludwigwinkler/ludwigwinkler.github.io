---
layout: post
title:  "Electromagnetic Radiation through Special Relativity"
category: blog
date:   2026-12-31
excerpt: "Moment(um) of Light"
highlighter: rouge
# image: "/blog/QuantumPhysics/planck_spectrum.gif"
---
{% include mathjax3.html %}

### What's Moving in a Light Wave?

- Catch a football and measure the push on your hands: the impulse $\int F_x\,dt$ tells us how much momentum changed hands.
- Replace the football with a short pulse of light and our hands with a freely floating black plate.
- The pulse travels to the right, the electric field shakes electrons up and down, yet the plate ends up moving to the right.
- **Where does the horizontal push come from?**
- Keep $E$ for energy and $\mathcal E$ for the electric field, as in the [Planck post](https://ludwigwinkler.github.io/blog/QuantumPhysics/).

### The Electric Field of a Moving Charge

- Start with two charges at rest: separate Coulomb's force into the field of the source $Q$ and the response of the test charge $q$.
- At a fixed distance $r$, the field strength $\lvert Q\rvert/(4\pi\varepsilon_0r^2)$ is the same in every direction.
- What changes if we move past the source?
- Light clock: derive time dilation, then length contraction along the motion, $L=L_0/\gamma$.
- Compare two charged plates moving parallel to their faces with the same plates moving perpendicular to them: when does the charge per area change?
- Use the field transformation for a purely electric rest frame: $\mathcal E_\parallel=\mathcal E_\parallel^{\prime}$, $\mathcal E_\perp=\gamma\mathcal E_\perp^{\prime}$.
- Apply both the coordinate and field transformations to a uniformly moving point charge.
- Widget from `why-moving-fields-are-squashed.html`: at equal distances the field is stronger sideways and weaker ahead and behind.
- The outline plots field strength, not the shape of the electron or the direction of the force.

### How a Neutral Wire Pushes an Electron

- Draw a wire horizontally above our test electron, with stationary positive ions and wire electrons drifting to the right.
- At rest in the lab: equal and opposite charges per meter, no net electric force outside the ideal wire.
- Widget from `wire-relativity-animation.html`: switch between the lab and the outside electron's frame for each direction of motion.
- **Move with the wire electrons:** the ion spacing contracts, the electron spacing increases and the now positive wire attracts us.
- **Move against them:** the wire looks negatively charged and repels us.
- **Move straight away from the wire:** neither row contracts along the wire, so why do we get pushed to the right?
- Freeze two ions at equal distances to our left and right: their horizontal pulls cancel.
- Replace them with two wire electrons: in our frame they move diagonally, so the line to one cuts through the broad side of its field and the other through the narrow end.
- Widget: step through the mirror pair, then sum over the wire to show the vertical forces cancel while the horizontal ones add up.
- **Move towards the wire:** the tilt reverses and so does the horizontal force.
- Return to the lab and compare all four arrows: the force is perpendicular to the velocity and reverses when we reverse the current.
- Identify the magnetic field around the wire, $B=I/(2\pi\varepsilon_0c^2r)$, and collect the four cases in $\mathbf F_B=q\mathbf v\times\mathbf B$.
- A magnetic force can change momentum without doing work: $\mathbf F_B\cdot\mathbf v=0$.

### From a Moving Charge to a Travelling Wave

- A charge moving at constant velocity has a distorted field but doesn't radiate in vacuum.
- Now give it a short upward kick: what does a distant charge see before the news of the kick reaches it?
- Sketch the old field outside a sphere of radius $ct$, the updated field inside and the transverse disturbance in between.
- Repeat the kick up and down to get a train of disturbances travelling away from the source.
- Distinguish the radiation field falling off as $1/r$ from the Coulomb field falling off as $1/r^2$.
- State the extra physical input explicitly: far from the source, a travelling plane wave in vacuum has $\mathbf B=\hat{\mathbf x}\times\boldsymbol{\mathcal E}/c$ for propagation along $+x$.
- Draw $\mathcal E_y$ and $B_z$ in phase and perpendicular to each other. Don't extrapolate the wire's drift speed to $c$.

### Why Does the Plate Move Forward?

- Return to our black plate and follow one electron as the incoming pulse passes it.
- The electric field does work through the electron's vertical velocity: $dE_{\text{absorbed}}/dt=q\mathcal E_yv_y$.
- The magnetic field gives precisely the sideways force we saw next to the wire: $dp_x/dt=qv_yB_z$.
- Substitute $B_z=\mathcal E_y/c$ and compare the two rates: $dp_x/dt=(1/c)\,dE_{\text{absorbed}}/dt$.
- Animate two half-cycles: reversing both $v_y$ and $B_z$ leaves their product unchanged.
- Why absorption matters: the electron can give energy back during part of a cycle. Net absorbed energy means a net forward impulse.
- Sum over the charges and integrate over the pulse for complete absorption without reflection: $\Delta p_{\text{plate}}=E/c$.
- **Before the pulse hit the plate, that momentum was in the electromagnetic field.**
- Divide a slice of the pulse into volume elements: energy density $u$ corresponds to forward momentum density $g_x=u/c$.
- Connect to the field energy from the Planck post: for this wave $u=\varepsilon_0\mathcal E_y^2$, so $g_x=\varepsilon_0\mathcal E_y B_z$.
- Sanity check: replace the absorber with a perfect mirror. Reversing the light's momentum doubles the impulse for a stationary mirror at normal incidence.

### One Packet of Light

- Nothing in the plate experiment required discrete energy.
- Now take a single photon with $E=h\nu$ and use $c=\nu\lambda$ to obtain $p=E/c=h\nu/c=h/\lambda$.
- What if we start with something that we already know has momentum, say an electron, and ask for its wavelength?
