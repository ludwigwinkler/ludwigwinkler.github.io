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

### Momentum in Classical Mechanics

- Throw a football at twice the speed and it carries twice the momentum. @: how is momentum defined? p = mv?
- Throw a ball with twice the mass at the original speed and we get the same result: $p=mv$.
- So if we set $m=0$, shouldn't we get $p=0$ as well?

### But Light Has No Mass

- Special relativity tells us that accelerating an object with nonzero rest mass to the speed of light would require infinite energy.
- Light travels at $c$ in a vacuum, so a photon has to have zero rest mass.
- And yet, if we shine light onto a freely floating plate that absorbs it, the plate starts moving.
- **So what exactly carries momentum in a light wave?**

### A Clock Made of Light

Let's bounce a pulse of light between two mirrors and count each crossing as one tick.
Now let's slide the whole clock to the right.
From the lab we see the light travel diagonally because by the time it reaches the other mirror, the mirror has moved.

{% include_relative html/2026-12-31-QM_ElectroMagneticRadiation.html widget="clock" title="One light clock, two points of view" height="370" %}

Select 'Inside the box' to ride along with the mirrors.
The table, stool and microscope slide past to the left, but the mirrors stay put and the light bounces straight up and down.

The box and the lab agree on which two events make up a tick: the light leaves one mirror and hits the other.
Inside the box, the mirrors are directly above one another and don't move, so the light only has to cross the gap between them.
From the lab, the second mirror has moved to the right by the time the light reaches it, so the light takes a longer, diagonal path.
It's the same bounce, but the box and the lab measure different distances for it.

Why doesn't the light simply travel faster in the lab to make up for the longer path?
This is where we use a starting point of special relativity: both the box and the lab measure the same speed $c$ for light in a vacuum.
Each observer divides the distance they measure by that same speed to get the time between the two bounces.

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\tau &= \frac{d_{\text{box}}}{c} &&\leftarrow \text{time measured in the box} \\
T &= \frac{d_{\text{lab}}}{c} &&\leftarrow \text{time measured in the lab}
\end{align*}
$$
</div>

The lab's path is longer, $d_{\text{lab}}>d_{\text{box}}$, so the same tick takes longer in the lab, $T>\tau$.
So one could say that either more time has passed outside the box in the lab for any amount of bounces to happen, or we could say that less time has passed inside the box.
But if we now stop the box moving, we have to align the two times again.
Here, it is important to note that an observer in the box would still measure the light travelling precisely at $c$ but compared to the outside, the light has covered less distance.
But something's gotta give, and the only remaining thing free to give is time itself.
Einstein showed with this thought experiment that in order for both observers doing the exact same number of bounces inside the box and outside the box with consatnt speed of light, time had to pass more slowly inside the box in order to achieve the same number of bounces because otherwise the observer inside the box could do more bounces which couldn't be aligned once we stopped the box moving.

How much longer?
Let's call the vertical gap between the mirrors $d=d_{\text{box}}$ and the speed of the box relative to the lab $v$.
During the time $T$ the box moves horizontally by $vT$, so the lab's diagonal path has a vertical side $d$ and a horizontal side $vT$.
Since the light covers a distance $cT$ along that diagonal, Pythagoras gives us

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
(cT)^2 &= d^2+(vT)^2 \\
T^2(c^2-v^2) &= d^2 \\
T &= \frac{1}{\sqrt{1-\frac{v^2}{c^2}}}\underbrace{\frac dc}_{\tau}.
\end{align*}
$$
</div>

At $v=0.6c$ the moving clock takes $1.25$ times as long to tick.
As $v$ approaches $c$, $\frac{1}{\sqrt{1-\frac{v^2}{c^2}}}$ grows without bound.
The same factor appears in the energy $E=\frac{mc^2}{\sqrt{1-\frac{v^2}{c^2}}}$ of a body with rest mass $m>0$, which is why no finite amount of energy can accelerate it to $c$.

<details markdown="1" style="margin: 1.25em 0; padding: 0.75em 1em; border: 1px solid #dce5e9; border-radius: 6px;">
<summary><strong>Why does a body at rest have $E_0=mc^2$?</strong></summary>

How much work do we have to do to accelerate a body of fixed mass $m$ from rest to speed $v_f$?
In one dimension we can use $F=dp/dt$ and $v=dx/dt$ to write

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
E(v_f)-E(0) &= \int_{x_0}^{x_1} F\,dx \\
&= \int_{t_0}^{t_1}\frac{dp}{dt}\frac{dx}{dt}\,dt \\
&= \int_0^{v_f} v\frac{dp}{dv}\,dv.
\end{align*}
$$
</div>

With $p=mv$ we'd simply get $\int_0^{v_f} mv\,dv=mv_f^2/2$.
Let's do the same thing with relativistic momentum,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
p(v)&=\frac{mv}{\sqrt{1-v^2/c^2}} \\
\frac{dp}{dv}
&=\frac{m}{\sqrt{1-v^2/c^2}}
+\frac{mv^2/c^2}{(1-v^2/c^2)^{3/2}} \\
&=m\frac{1-v^2/c^2+v^2/c^2}{(1-v^2/c^2)^{3/2}} \\
&=\frac{m}{(1-v^2/c^2)^{3/2}}.
\end{align*}
$$
</div>

Substituting $z=1-v^2/c^2$ gives us $v\,dv=-c^2\,dz/2$, such that

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
E(v_f)-E(0)&=\int_0^{v_f}\frac{mv}{(1-v^2/c^2)^{3/2}}\,dv \\
&=-\frac{mc^2}{2}\int_1^{1-v_f^2/c^2} z^{-3/2}\,dz \\
&=mc^2\left[-\frac{1}{\sqrt z}\right]_{1-v_f^2/c^2}^{1} \\
&=\frac{mc^2}{\sqrt{1-v_f^2/c^2}}-mc^2.
\end{align*}
$$
</div>

But the work only tells us the *difference* in energy.
So how do we know what $E(0)$ is?

Let's look at the same body from two points of view.
In the first we're sitting next to it, so its momentum is zero, but we don't yet know its energy $E(0)$.
In the second we're moving to the left at speed $v_f$, so the body moves to the right at speed $v_f$ relative to us.

Here we need a result from special relativity that we haven't derived: when we change observers, energy and momentum mix.
In particular, the new observer calculates the body's momentum from **both** its old momentum and its old energy,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
p_{\text{new}}
&=\frac{p_{\text{old}}+(v_f/c^2)E_{\text{old}}}{\sqrt{1-v_f^2/c^2}}
\\
&=\frac{v_f E(0)/c^2}{\sqrt{1-v_f^2/c^2}},
\end{align*}
$$
</div>

where the old observer was sitting next to the body, so $p_{\text{old}}=0$ and $E_{\text{old}}=E(0)$.
But we already have another way to calculate the momentum of a body moving at $v_f$: plug that speed into the momentum formula we used for the work integral.
Both calculations have to give the same momentum,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{mv_f}{\sqrt{1-v_f^2/c^2}}
&=\frac{(E(0)/c^2)v_f}{\sqrt{1-v_f^2/c^2}}
\\
m
&=\frac{E(0)}{c^2}
\\
E(0)
&=mc^2.
\end{align*}
$$
</div>

We can cancel the common speed factor because we chose a moving observer, with $v_f>0$.
The work integral tells us how much energy we add by speeding the body up, while the change of observer tells us how much energy it had before we started.

Adding this rest energy back to the work leaves $E(v_f)=mc^2/\sqrt{1-v_f^2/c^2}$.
At low speeds the same expression becomes

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
E(v_f)
&=
\frac{mc^2}{\sqrt{1-v_f^2/c^2}}
\\
&\approx
mc^2\left(1+\frac12\frac{v_f^2}{c^2}\right)
\\
&=
mc^2+\frac12mv_f^2.
\end{align*}
$$
</div>

So the familiar kinetic energy sits on top of the rest energy.

</details>

### Why Does the Ruler Get Shorter?

Let's time how long it takes a one metre ruler to pass a single clock in the lab.
We start the clock when the front passes and stop it when the back passes.

{% include_relative html/2026-12-31-QM_ElectroMagneticRadiation.html widget="ruler" title="One metre, measured in the lab" height="240" %}

How can we measure 80 cm in the lab while someone riding on the ruler measures a full metre?
Let's follow the same two events from both points of view: the front passes the lab clock, then the back passes it.
Everyone agrees on what the lab clock reads at each crossing.
What changes is how much time passes between those crossings according to clocks in each frame.

From the ruler's point of view, its ends sit a distance $L_0$ apart and the lab clock moves from one end to the other at speed $v$.
A clock at each end, synchronized in the ruler's frame, would give an elapsed time of $L_0/v$ between the crossings.
But that's the time read off **two clocks on the ruler**, not the time recorded by the **one lab clock** moving past them.
By time dilation, that moving clock records the shorter interval $\Delta t=\frac{L_0}{v}\sqrt{1-\frac{v^2}{c^2}}$.

Back in the lab, both crossings happen at the same place, right next to that one clock.
Between those crossings the ruler moves forward by exactly its length $L$ as measured in the lab, so we multiply the lab clock's reading by the speed of the ruler to obtain

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
L &= v\Delta t \\
&= v\frac{L_0}{v}\sqrt{1-\frac{v^2}{c^2}} \\
&= L_0\sqrt{1-\frac{v^2}{c^2}}.
\end{align*}
$$
</div>

At $0.6c$ we measure 80 cm along the direction of motion.
The rider still measures a full metre.
To measure a length directly, we have to record both ends *at the same time*, and the lab and the rider disagree about which events count as simultaneous.
They agree on the crossings and on the lab clock's readings, but their simultaneous snapshots of the ruler are different.

### An Electron Next to a Wire

Now replace the marks on the ruler with positive ions and let electrons drift past them to the right.
In the lab we have just as much positive as negative charge per metre, so our ideal wire is neutral.
Place a single electron below it and leave it at rest for now.

{% include_relative html/2026-12-31-QM_ElectroMagneticRadiation.html widget="wire" title="One wire, two observers" height="314" %}

Select 'With the flow' to give our outside electron the same speed as the wire electrons ($0.6c$ for the animation, ridiculously fast for a wire).
The spacing in the wire hasn't changed in the lab, yet our electron gets pulled towards it.

Switch to the outside electron's view.
The positive ions now rush past us, so their spacing contracts.
The wire electrons on the other hand were moving and now stand still, so their spacing increases.
For every 10 cm between neighboring ions and between neighboring electrons in the lab, we now measure 8 cm between ions and 12.5 cm between electrons.

We therefore count more positive than negative charge per metre and our electron gets attracted to the wire.
**The force we call magnetic in the lab is electric in the instantaneous rest frame of our electron.**

### Where Does the Push Come From?

- Send a pulse of light from left to right and watch an electron in the plate.
- The electric field shakes the electron up and down. How does that push the plate to the right?
- The moving electron also feels a magnetic force. As the plate absorbs energy, it gains momentum in the direction the light travels.
- Compare the energy and momentum transferred by the pulse to obtain $p=E/c$. The electromagnetic field carried that momentum before the pulse hit the plate.
- For a single photon, plug in $E=h\nu$ and $c=\nu\lambda$ to get $p=h/\lambda$.
