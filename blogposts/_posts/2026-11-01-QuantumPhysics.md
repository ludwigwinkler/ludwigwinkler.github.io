---
layout: post
title:  "A Machine Learners Intro to Quantum Physics"
category: blog
date:   2026-11-01
excerpt: "What's up with the cat?"
highlighter: rouge
# image: "/blog/blogthumbnails/FeynmanKac.png"
---
{% include mathjax3.html %}

[ Ludi ]: #
Our recognizable world at the level that we humans observe it is governed by continuous physics.
There might be discrete behavior in some things but for the most part physical things change smoothly and continuously.
You kick a ball and it flies in a continuous arc where position, velocity and acceleration changes continuously over the length of its trajectory.
You heat up water and you can see how the temperature rises smoothly and at the end you can pour yourself a nice tea.

That was the world that physicists observed around 1900.
Almost every observable behavior was governed by Newtonian physics and could be explained to a very satisfactory extend.
The first flight would take off in 1903 but the basic physics were known that governed the equations of flight.
Heat and thermodynamics was well understood to the extend that predictions could be made.
The understanding even went so far that physicsts claimed that physics was essentially solved.
In general, physicists had satisfactory equations for almost all observable things and could make accurate predictions for them.

Except for a hot box.

That one stumped physicists.
If you have seen the movie 'Se7en' almost 100 years later (personally I don't like scary movies), the folks back then would have probably asked themselves "What's in the box?".
With foresight 20/20, a lot of things in quantum physics seem to revolve around boxes and sometimes you add a cat that's alive and/or dead, depending on how you ask.
But that's a hint for another blog post.

### What's up with the hot box?

[ Ludi ]: #

So we hinted at a hot box emitting light.
In order to understand that, we first have to understand how temperature interacts with atoms and their components and how this is tied to electromagnetic radiation.

Thermal energy (and thus temperature by extension) the random motion of the matter itself, mostly atoms vibrating and bumping into each other, plus free electrons darting about in metals.
That motion shakes charges, and shaking charges give off radiation.
So radiation is one way thermal energy gets out, which is why the Sun can warm you through empty space.
In a closed box in equilibrium, a small share of the energy is carried by the radiation, and the matter and the radiation keep trading it.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="hot-atom" %}

If we now repeat those two atoms and their moving electrons periodically we obtain a lattice of these atoms where neighboring electrons keep exchanging energy.
So within a lattice of regularly placed atoms and their electrons, the thermal energy is exchanged constantly.

So what happens at the surface of such a material?
There the atoms essentially only have neighbors to their left which soak up the radiation, and to the right the surface electrons are free to give off their energy into the emptiness of the space.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="hot-wall" %}

If you have ever watched a piece of iron in a fire, you might have noticed that it first glows red, then orange and yellow, and at some point almost white.
So why that order?

Drag the slider in the animation above and watch the waves.
At room temperature essentially everything is infrared, which our eyes simply can't see.
There are some funky animals out there that are apparently able to 'see' in the infrared spectrum, like pit vipers, which do it with little pits on their face rather than with their eyes.
As we heat up the wall, red is the first visible color to show up because it has the lowest frequency of all the colors we can see.
In modern terms, one photon at frequency $\nu$ carries the energy $E=h\nu=hc/\lambda$.
Red has the longest wavelength $\lambda$ and therefore the smallest energy per photon among all visible colors.
At lower temperatures, these cheaper excitations are less strongly suppressed than green and blue ones, so the visible tail of the thermal radiation first appears red.
This is only the energy per photon, not the total energy of a red beam, which can still be large if it contains many photons.
That frequency-dependent energy step is what Max Planck figured out and where we are headed.

But red doesn't stop there.
With more heat all waves keep growing, and green and blue grow much faster than red.
Going from 1,500 K to 3,000 K, the average energy of a red oscillator goes up about 1,000-fold, whereas that of a violet one goes up about 60,000-fold.
Once they are all large enough, our eyes receive the whole mix and call it 'white'.

On average, a single blue oscillator never holds more energy than a single red one.
But there are many more ways to fit short waves into a box than long ones, which is how blue light can still catch up (and why the hottest stars look bluish).

Now let's create a box and place a wall opposite of our original wall.
Let us also think about the neighboring particle setup further up in the text.
It said that if an electron gets excited, it will absorb the energy, therefore move faster and thus emit electromagnetic radiation itself again which it radiates off.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="hot-box" %}

The immediate thing to notice is that once the second wall get's excited and the wave is essentially confined, it's starts to behave like a standing wave of sorts.

So why do we end up with a standing wave and not just a big mess of waves running back and forth?

The walls send the wave back and forth for a very large number of round trips, each one twice the length $L$ of the box.
If a whole number of wavelengths fits into a round trip, crest lands on crest, lap after lap, and the wave builds up.
If not, every lap arrives a bit more shifted than the one before, such that crests and troughs essentially cancel each other out.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="standing-wave" %}

Living in Berlin, I go dancing to techno and I had some fun nights, days and nights again.
Parallel to a DJ, there are also visual artists (VJ's) doing visuals to support the music.
Starting in my third undergraduate semester as a assistant teacher for my program's Signals & Systems lecture, I noticed how even VJ's in techno clubs use signal processing to create stunning visuals.
The animation above reminds me of that.

But where does the 'eventually' come from?
Our second wall starts out cold and keeps quite a bit of the energy for itself, so the returning wave is weaker than the outgoing one and the sum still travels a bit.
Only when both walls are equally warm does each wall give back as much as it takes in, and there is no net flow of energy in either direction.

In a real box we don't get one tidy wave but a huge number of standing waves on top of each other, whose heights keep jittering as countless atoms emit at random moments.
Their fixed points stay put though, because those are dictated by the walls.


### From travelling waves to oscillators

The animations above mostly served the purpose of creating some intuition as to what happens when we heat up a box (without Schroedingers cat) and how a heated wall
dispenses electromagnetic radiation due to the electrons moving.
We'll now switch over to the walls being perfect conductors which metals are to a sufficient extent for all intents and purposes.
That has the implication that since the electrons can move very, very freely through the metal.
In a metal, electrons don't really belong to any particular atom, so they can swish around the metal at around 1,000 km/s.
So as soon as we apply an electromagnetic field, the electrons almost instantaneously move in the electromagnetic field.
Their movement along the field induces a second electromagnetic field of their own, almost instantaneously cancelling the original one.
Inside the metal, the two electromagnetic fields add to nearly zero. on the outside, the electrons inverse field travels back as a reflection.

#### Why reflection produces a standing wave

Take an electric field polarized parallel to the walls, and denote that field component by $\mathcal E(x,t)$.
At a perfectly conducting surface, this component must vanish: the conductor's charges respond so that there is no tangential electric field at the wall.
The boundary conditions are therefore

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\mathcal E(0,t)=\mathcal E(L,t)=0
\qquad\text{for every }t.
$$
</div>

The words **for every $t$** matter.
A single travelling wave might happen to be zero at a wall at one instant, but its next crest would make the field nonzero again.
Reflection supplies a second wave travelling in the opposite direction, with exactly the phase needed to cancel the first wave at the surface.

For example, consider these two waves:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\mathcal E_{\rightarrow}(x,t)&=A\sin(kx-\omega t),
\\
\mathcal E_{\leftarrow}(x,t)&=A\sin(kx+\omega t).
\end{align*}
$$
</div>

Here $\lambda$ is the wavelength and $\nu$ is the frequency in hertz.
The wavenumber is $k=2\pi/\lambda$, the angular frequency is $\omega=2\pi\nu=ck$, and $c$ is the speed of light.
At $x=0$, the two fields are $-A\sin(\omega t)$ and $+A\sin(\omega t)$, so they cancel at every instant.
Inside the cavity, their sum is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\mathcal E(x,t)
&=A\sin(kx-\omega t)+A\sin(kx+\omega t)
\\
&=\underbrace{2A\sin(kx)}_{\text{fixed spatial pattern}}
\underbrace{\cos(\omega t)}_{\text{oscillating amplitude}}.
\end{align*}
$$
</div>

This is a **standing wave**.
The two constituent waves still travel, but their sum has nodes that stay in the same places.
Between the nodes, the field grows, shrinks, and reverses direction instead of carrying a crest across the box.

We have satisfied the left wall automatically.
The right wall adds another condition: $\sin(kL)$ must also vanish.
Thus

<div style="overflow-x: auto; overflow-y: hidden;">
$$
k_nL=n\pi,
\qquad
k_n=\frac{n\pi}{L},
\qquad
\lambda_n=\frac{2L}{n},
\qquad
\nu_n=\frac{nc}{2L},
\qquad n=1,2,3,\ldots
$$
</div>

Only an integer number of half-wavelengths fits between the walls.
Each allowed spatial pattern is a **mode**, and a general field in the cavity can be built by superposing these modes.
The walls have selected the frequencies; they have not yet told us how strongly any mode is excited.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="what-is-a-mode" %}

#### Why one mode is a harmonic oscillator

Once we choose a mode, its spatial shape is fixed.
The only thing left to evolve is its amplitude.

Where does its equation of motion come from?
Inside the empty cavity, the electric field obeys the wave equation,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{\partial^2\mathcal E(x,t)}{\partial t^2}
=
c^2\frac{\partial^2\mathcal E(x,t)}{\partial x^2}.
\end{align*}
$$
</div>

Why is the spatial shape a sine in the first place?

<details markdown="1" style="margin: 1.25em 0; padding: 0.75em 1em; border: 1px solid #dce5e9; border-radius: 6px;">
<summary><strong>From the wave equation to a sine-shaped mode</strong></summary>

We start by looking for a solution whose dependence on space and time can be separated,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\mathcal E(x,t)
=
X(x)T(t).
\end{align*}
$$
</div>

Putting this product into the wave equation gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
X(x)\ddot T(t)
&=
c^2X''(x)T(t),
\\
\frac{\ddot T(t)}{c^2T(t)}
&=
\frac{X''(x)}{X(x)}.
\end{align*}
$$
</div>

The left side depends only on time and the right side depends only on space.
They can be equal for every $x$ and $t$ only if both are equal to the same constant.
We write this constant as $-k^2$, which leaves us with two ordinary differential equations,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{\ddot T(t)}{c^2T(t)}
&=
\frac{X''(x)}{X(x)}
=
-k^2,
\\
X''(x)+k^2X(x)
&=
0,
\\
\ddot T(t)+c^2k^2T(t)
&=
0.
\end{align*}
$$
</div>

Why the minus sign?
Choosing zero gives a linear spatial function, while choosing a positive constant gives exponential functions.
Either shape can vanish at both walls only by vanishing everywhere, so neither produces a nontrivial cavity mode.

To solve the remaining spatial equation, try $X(x)=e^{rx}$.
Here $r$ is an unknown constant, not another coordinate.
Since the exponent $rx$ must be dimensionless, $r$ has units of inverse length.
The exponential is useful because differentiating it twice only pulls down two factors of $r$,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
X''(x)
&=
r^2e^{rx}.
\end{align*}
$$
</div>

Substituting this trial function into the spatial equation gives the characteristic equation

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
X''(x)+k^2X(x)
&=
r^2e^{rx}+k^2e^{rx}
\\
&=
(r^2+k^2)e^{rx}
=
0,
\\
r^2+k^2
&=
0,
\\
r
&=
\pm ik.
\end{align*}
$$
</div>

The roots are imaginary, so the two solutions $e^{ikx}$ and $e^{-ikx}$ oscillate instead of growing or shrinking.
Here $i$ is the imaginary unit with $i^2=-1$.

Why do these complex exponentials give us sine and cosine?
Start from the Taylor series of the exponential and separate its even and odd powers,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
e^{i\theta}
&=
\sum_{n=0}^{\infty}\frac{(i\theta)^n}{n!}
\\
&=
\left(
1-\frac{\theta^2}{2!}+\frac{\theta^4}{4!}-\ldots
\right)
+
i\left(
\theta-\frac{\theta^3}{3!}+\frac{\theta^5}{5!}-\ldots
\right)
\\
&=
\cos(\theta)+i\sin(\theta).
\end{align*}
$$
</div>

The real bracket is exactly the Taylor series of $\cos(\theta)$, while the imaginary bracket is the Taylor series of $\sin(\theta)$.
Replacing $\theta$ by $-\theta$ gives the second identity,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
e^{i\theta}
&=
\cos(\theta)+i\sin(\theta),
\\
e^{-i\theta}
&=
\cos(\theta)-i\sin(\theta).
\end{align*}
$$
</div>

Adding and subtracting these two equations recovers the real functions,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\cos(\theta)
&=
\frac{e^{i\theta}+e^{-i\theta}}{2},
\\
\sin(\theta)
&=
\frac{e^{i\theta}-e^{-i\theta}}{2i}.
\end{align*}
$$
</div>

With $\theta=kx$, the general combination of the two exponential solutions can therefore be rewritten, using new constants $A$ and $B$, as the real-valued spatial function

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
X(x)
=
A\cos(kx)+B\sin(kx).
\end{align*}
$$
</div>

The conducting walls require $X(0)=X(L)=0$.
The first wall removes the cosine term,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
X(0)
&=
A\cos(0)+B\sin(0)
\\
&=
A
=
0.
\end{align*}
$$
</div>

The second wall then requires

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
X(L)
&=
B\sin(kL)
=
0.
\end{align*}
$$
</div>

We don't want the trivial solution $B=0$, since that would mean there is no field at all.
Thus $\sin(kL)=0$, which happens only when $kL$ is an integer multiple of $\pi$,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
k_nL
&=
n\pi,
\\
k_n
&=
\frac{n\pi}{L},
\\
X_n(x)
&=
B_n\sin\left(\frac{n\pi x}{L}\right)
=
B_n\sin(k_nx).
\end{align*}
$$
</div>

The constant $B_n$ can be absorbed into the time-dependent amplitude.
Calling that complete amplitude $q_n(t)$ gives $\mathcal E_n(x,t)=q_n(t)\sin(k_nx)$, which is exactly the form used below.

Okay, but enough of waves and wave function, let's get back to business.

</details>

For mode $n$, the walls have already selected the spatial shape $\sin(k_nx)$, while $q_n(t)$ tells us how strongly that pattern is excited,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\mathcal E_n(x,t)
=
q_n(t)\sin(k_nx).
\end{align*}
$$
</div>

Putting this mode into the wave equation gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\ddot q_n(t)\sin(k_nx)
&=
c^2q_n(t)\frac{\partial^2}{\partial x^2}\sin(k_nx)
\\
&=
-c^2k_n^2q_n(t)\sin(k_nx),
\\
\ddot q_n(t)+c^2k_n^2q_n(t)
&=
0.
\end{align*}
$$
</div>

The shared spatial pattern $\sin(k_nx)$ factors out, leaving only an equation for the mode amplitude.
Since $\omega_n=ck_n$, and dropping the subscript now that we are looking at one mode, we obtain

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\ddot q+\omega^2q=0,
\qquad
q(t)=Q\cos(\omega t+\phi).
$$
</div>

This is exactly the equation for a mass on a spring.
There is no literal mass bouncing around inside the cavity: the oscillator coordinate describes the strength of one electromagnetic field pattern.

What energy does this oscillator store?
Electromagnetic energy is quadratic in the electric and magnetic fields.
Integrating those contributions over the cavity and absorbing the mode's normalization into $q$ and its conjugate momentum $p=\dot q$ gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
E_\nu(q,p)=\frac12p^2+\frac12\omega^2q^2.
}
$$
</div>

This is exactly the Hamiltonian of a harmonic oscillator whose mass has been normalized to one.
The Hamiltonian is the total energy written as a function of the phase-space coordinates $(q,p)$.
For an oscillator with mass $m$, generalized position $q$, conjugate momentum $p$ and frequency $\omega$, it is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
H(q,p)
&=
\underbrace{\frac{p^2}{2m}}_{\text{kinetic energy}}
+
\underbrace{\frac12m\omega^2q^2}_{\text{potential energy}}.
\end{align*}
$$
</div>

The normalization of the field mode absorbs its effective mass into $q$ and $p$, which sets $m=1$ and turns this Hamiltonian into equation (4).
Here $q$ is a **generalized position**: it measures the amplitude of the electromagnetic mode rather than the location of a physical object.
Its conjugate momentum is $p=\dot q$ in this normalization.

Hamilton's equations now give

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\dot q
&=
\frac{\partial H}{\partial p}
=
p,
\\
\dot p
&=
-\frac{\partial H}{\partial q}
=
-\omega^2q,
\\
\ddot q
&=
-\omega^2q.
\end{align*}
$$
</div>

Rearranging the final line gives $\ddot q+\omega^2q=0$, so the Hamiltonian in equation (4) produces exactly the oscillator dynamics in equation (3).

The two terms describe the exchange between the magnetic and electric contributions to the mode's energy, just as a mechanical oscillator exchanges kinetic and potential energy.
When the electric field passes through zero, the mode's energy has not disappeared: it is stored in the magnetic field.

Without energy exchange with its surroundings, the mode keeps this same total energy throughout its oscillation.
A larger amplitude $Q$ means more energy, not a higher frequency.
In classical physics, $Q$ can vary continuously, so the mode can store any nonnegative energy.
**Discrete allowed frequencies do not imply discrete allowed energies.**
That second kind of discreteness will be Planck's step.

### Classical equipartition pays every mode, and the bill diverges

Until now we treated the walls as perfect mirrors because that made the allowed standing waves easy to find.
Real walls also absorb and emit a little light.
Given enough time, this back and forth reaches a balance: on average, the walls emit as much energy as they absorb, and the light reaches the same temperature $T$.
The standing-wave shapes stay the same, but the amount of energy stored at each frequency can change.
This final mix of light is blackbody radiation, whose spectrum we now want to calculate.

The walls act as a heat bath for our oscillators.
We already know each mode's energy function $E_\nu(q,p)=\frac12p^2+\frac12\omega^2q^2$; what we need now is the probability of finding it at a particular $(q,p)$.
In the canonical ensemble, a configuration with energy $E_\nu(q,p)$ receives the Boltzmann weight

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
P(q,p)
&\propto
\exp\left[-\frac{E_\nu(q,p)}{k_BT}\right]
\\
&=
\exp\left[-\frac{p^2}{2k_BT}\right]
\exp\left[-\frac{\omega^2q^2}{2k_BT}\right].
\end{align*}
$$
</div>

The distribution factorizes into two Gaussians.
Reading off their variances gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\mathbb{V}[p] = \mathbb{E}[p^2]=k_BT,
\qquad
\mathbb{V}[q] = \mathbb{E}[q^2]=\frac{k_BT}{\omega^2}.
$$
</div>

These are two contributions to the energy of the same mode, not two different modes.
The first piece, $\frac12p^2$, is the momentum or kinetic-like part.
Since $p=\dot q$, it is large when the mode amplitude is changing quickly.
For our electromagnetic mode, this term tracks the energy stored in the magnetic field.

The second piece, $\frac12\omega^2q^2$, is the position or potential-like part.
It is large when the electric-field amplitude $q$ is far from zero.
At a turning point, $q$ is largest and $p=0$, so the energy sits entirely in this piece.
A quarter-period later, $q=0$ and $p$ is largest, so the same energy has moved into the momentum piece.

Thermal equilibrium does not stop this back and forth.
It tells us the average size of each fluctuating piece.
We can now put the two variances back into their corresponding energy terms:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\mathbb{E}\left[\frac12p^2\right]
&=
\frac12k_BT,
\\
\mathbb{E}\left[\frac12\omega^2q^2\right]
&=
\frac12\omega^2\frac{k_BT}{\omega^2}
=
\frac12k_BT.
\end{align*}
$$
</div>

Each quadratic degree of freedom receives $\frac12k_BT$, so one electromagnetic mode receives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{aligned}
\mathbb{E}_{\text{classical}}[E_\nu]
&=
\mathbb{E}\left[
\frac12p^2+\frac12\omega^2q^2
\right]
\\
&=
\frac12\mathbb{E}[p^2]
+
\frac12\omega^2\mathbb{E}[q^2]
\\
&=
\frac12k_BT
+
\frac12\omega^2\frac{k_BT}{\omega^2}
\\
&=
k_BT.
\end{aligned}
$$
</div>

What's interesting is that this is independent of the original frequency of the oscillator.
This is also known as the equipartition principle.
It means that energy is distributed equally on average, not that every snapshot is perfectly even.
A temporary fluctuation can put more energy into one mode, but no mode keeps that advantage over time.
A high-frequency mode does fluctuate with a smaller amplitude, since $\mathbb{E}[q^2]\propto 1/\omega^2$, but its restoring force is larger by exactly the compensating factor $\omega^2$.
Classical equipartition therefore pays every mode the same average wage $k_BT$, no matter how quickly it oscillates.
In plain English, every mode receives the same average energy even though the waves do not all swing with the same amplitude.

So what does that mean for our box?
The distance between the walls selects which frequencies are allowed, namely $\nu_n = n c / 2L$, but while there is a lowest one, there is no highest one.
We can always squeeze one more half-wave between the walls, and then one more, and one more.

The cavity already allows all of these modes; heating does not create them.
At this point it is tempting to say that all oscillators are equally probable, but that is not quite the statement.
Every allowed mode already exists, while its amplitude and energy fluctuate.
For one classical mode, the energy $E$ follows the Boltzmann distribution

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
p_\nu(E)
&=
\underbrace{\frac{1}{k_BT}}_{\text{normalization}}
\exp\left(-\frac{E}{k_BT}\right),
\qquad E\geq 0.
\end{align*}
$$
</div>

Large energies in one particular mode are therefore exponentially unlikely.
The infinity is not hiding inside one oscillator.
But the average of this distribution is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\mathbb{E}[E_\nu]
&=
\int_0^\infty
E\,
\frac{1}{k_BT}
\exp\left(-\frac{E}{k_BT}\right)
dE
\\
&=
k_BT,
\end{align*}
$$
</div>

which is the same frequency-independent result we obtained from the two quadratic terms above.

Now let's temporarily stop counting after $N$ modes.
The expected total energy is then simply

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
U_N
&=
\sum_{n=1}^{N}\mathbb{E}[E_n]
\\
&=
\underbrace{k_BT+k_BT+\ldots+k_BT}_{N\text{ modes}}
\\
&=
Nk_BT.
\end{align*}
$$
</div>

Each individual payment is finite.
The problem appears when classical electromagnetism lets us remove the cutoff and take $N\rightarrow\infty$.
It is like paying \\$1 into infinitely many accounts.

In three dimensions the divergence is even faster because the number of available electromagnetic modes grows with frequency.
Including the two polarizations, the number of modes in the interval from $\nu$ to $\nu+d\nu$ is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
g(\nu)d\nu
&=
\frac{8\pi V\nu^2}{c^3}d\nu.
\end{align*}
$$
</div>

If we only count frequencies up to some temporary cutoff $\nu_{\max}$, equipartition predicts

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
U(\nu_{\max})
&=
\int_0^{\nu_{\max}}
\underbrace{k_BT}_{\text{energy per mode}}
\underbrace{\frac{8\pi V\nu^2}{c^3}}_{\text{modes per frequency}}
d\nu
\\
&=
\frac{8\pi Vk_BT}{3c^3}\nu_{\max}^3
\\
&\xrightarrow{\nu_{\max}\rightarrow\infty}
\infty.
\end{align*}
$$
</div>

So what role does the heat bath play?
It fixes the temperature $T$ while we ask what thermal equilibrium should look like.
For every finite cutoff, the bath would only have to supply a finite energy.
But as we count more of the modes that classical theory already contains, the required energy keeps growing without bound.
Maintaining the same nonzero temperature after removing the cutoff would therefore require the idealized bath to supply unlimited energy.

A real heat bath cannot do that, of course.
The conclusion is not that a real box literally fills with infinite energy.
The conclusion is that classical electromagnetism and equipartition cannot produce a finite thermal equilibrium at nonzero temperature.
That failure is the actual catastrophe.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="equipartition-modes" %}

The resulting Rayleigh-Jeans spectrum therefore grows as $\nu^2$: higher-frequency intervals contain more modes, while classical equipartition still assigns $k_BT$ to each one.
Ehrenfest later gave this failure its memorable name: the **ultraviolet catastrophe**.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="uv-spectrum" %}

This is not the sort of disagreement one repairs with a missing factor of $2$ or $\pi$.
The measured spectrum contains a temperature-dependent crossover: above some frequency, thermal excitation becomes increasingly unlikely.
Classical electromagnetism plus equipartition has no way to construct such a frequency scale from $c$, $k_B$, and $T$.
Nothing in the theory tells a mode that it has become too expensive to excite.

Planck's constant $h$ provides the missing exchange rate.
It turns a frequency into an energy through $h\nu$, which can then be compared with the thermal scale $k_BT$.
Historically, however, Planck did not start by declaring that energy equals $h\nu$ and working forward.
He first found a formula that fit the spectrum and then worked backwards to the entropy that could produce it.

### Planck: What if, hypothetically speaking, energy was discrete?

The modern version of the story is almost suspiciously clean:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
E_n=nh\nu,
\qquad n=0,1,2,\ldots
$$
</div>

Assume these energies, calculate a partition function, and Planck's law drops out.
That derivation is useful, and we will do it shortly, but it reverses the historical order.
Planck arrived at the radiation law first.
The finite energy elements entered when he tried to explain the law through entropy and Boltzmann's counting.

#### December 1900: reluctantly count with Boltzmann

Planck modelled matter in the cavity walls as tiny charged oscillators, or resonators, each exchanging energy with radiation at its own frequency.

Planck had resisted Boltzmann's probabilistic interpretation of entropy for years.
Still, Boltzmann's relation was the available bridge between a macroscopic entropy and microscopic arrangements:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
S=k_B\ln W,
}
$$
</div>

where $W$ is the number of microscopic arrangements compatible with the macroscopic energy.

##### Step 1: make the energy countable

Consider $N$ distinguishable resonators of the same frequency with total energy $E$.
The word distinguishable matters here: resonator 1 sits at a different location in the cavity wall than resonator 2, so exchanging their energies gives us a different microscopic arrangement.

Now we immediately run into a problem.
If the energy is continuous, then the first resonator could hold $0.1E$, or $0.1001E$, or $0.10001E$, and so on.
There are uncountably many ways to distribute the energy, which means that $W$ is not yet a finite object that we can count.

Planck therefore introduced a small energy element $\varepsilon$ and wrote the total energy as an integer number $P$ of these elements:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
E=P\varepsilon,
\qquad
P=0,1,2,\ldots
$$
</div>

At this point $\varepsilon$ is just a counting unit.
Instead of asking how an arbitrary continuous energy $E$ is shared, we ask how $P$ identical energy elements are shared.
The energy of resonator $i$ can then be written as

<div style="overflow-x: auto; overflow-y: hidden;">
$$
E_i=p_i\varepsilon,
\qquad
p_i\in\{0,1,2,\ldots\},
$$
</div>

and conservation of energy becomes

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\sum_{i=1}^{N}p_i=P.
$$
</div>

So the microscopic states are no longer arbitrary real-valued energies.
They are integer tuples

<div style="overflow-x: auto; overflow-y: hidden;">
$$
(p_1,p_2,\ldots,p_N)
$$
</div>

whose entries add up to $P$.
This is now something we can actually count.

##### Step 2: count the energy assignments

We are distributing $P$ **identical energy packets** over $N$ **distinguishable slots**, the resonators, with empty slots allowed.
This is the standard **stars-and-bars** count: arrange $P$ packets and $N-1$ dividers in $P+N-1$ positions.
Choosing the divider positions, or equivalently the packet positions, gives the binomial coefficient

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
W
&=
\binom{P+N-1}{N-1}
\\
&=
\binom{P+N-1}{P}
\\
&=
\frac{(P+N-1)!}{P!(N-1)!}.
\end{align*}
$$
</div>

This number $W$ is the bridge Planck needed.
It translates one macroscopic statement, "the resonators share total energy $E$", into the number of microscopic ways in which that statement can be true.

Let's turn those integer tuples into something we can see.
The nine resonators below all have the same frequency, and each red dot represents one energy element $\varepsilon$.
Redistributing the dots changes the microscopic assignment $(p_1,\ldots,p_9)$, but not the total energy $E=P\varepsilon$.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="planck-packets" %}

##### Step 3: turn the count into an entropy

Boltzmann tells us to take the logarithm:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
S_N
&=
k_B\ln W
\\
&=
k_B
\left[
\ln(P+N-1)!
-\ln P!
-\ln(N-1)!
\right].
\end{align*}
$$
</div>

Here $S_N$ is the entropy of all $N$ resonators together.
Planck was interested in a macroscopic collection, so both $N$ and $P$ are enormous.
We can therefore use Stirling's approximation,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\ln n!
\approx
n\ln n-n.
$$
</div>

We also neglect the difference between $N-1$ and $N$, which becomes irrelevant for a macroscopic number of resonators.
Substituting Stirling's approximation gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{S_N}{k_B}
&\approx
(P+N)\ln(P+N)
-(P+N)
\\
&\quad
-P\ln P
+P
\\
&\quad
-N\ln N
+N.
\end{align*}
$$
</div>

The terms without logarithms cancel:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
-(P+N)+P+N=0,
$$
</div>

so we are left with

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac{S_N}{k_B}
\approx
(P+N)\ln(P+N)
-P\ln P
-N\ln N.
$$
</div>

##### Step 4: rewrite everything per resonator

Let

<div style="overflow-x: auto; overflow-y: hidden;">
$$
U=\frac{E}{N}
$$
</div>

be the mean energy of one resonator.
Since $E=P\varepsilon$, the mean number of energy elements per resonator is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac{P}{N}
=
\frac{E}{N\varepsilon}
=
\frac{U}{\varepsilon},
$$
</div>

It is convenient to temporarily give this ratio a short name,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
x=\frac{P}{N}=\frac{U}{\varepsilon}.
$$
</div>

We can now write $P=Nx$ and $P+N=N(x+1)$.
Substituting these into the total entropy gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{S_N}{k_B}
&\approx
N(x+1)\ln\left[N(x+1)\right]
-Nx\ln(Nx)
-N\ln N
\\
&=
N(x+1)\left[\ln N+\ln(x+1)\right]
\\
&\quad
-Nx\left[\ln N+\ln x\right]
-N\ln N.
\end{align*}
$$
</div>

All terms proportional to $\ln N$ cancel as well:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
N(x+1)\ln N-Nx\ln N-N\ln N=0.
$$
</div>

Dividing by $N$ gives the entropy $S=S_N/N$ of one resonator,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
S
=
k_B
\left[
(1+x)\ln(1+x)
-x\ln x
\right].
$$
</div>

Finally substitute $x=U/\varepsilon$:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
S(U)
=
k_B
\left[
\left(1+\frac{U}{\varepsilon}\right)
\ln\left(1+\frac{U}{\varepsilon}\right)
-
\frac{U}{\varepsilon}
\ln\left(\frac{U}{\varepsilon}\right)
\right].
}
$$
</div>

This formula deserves a pause.
We started from a purely combinatorial question about distributing integer energy elements.
After taking the logarithm and passing to large numbers, that count has become a smooth thermodynamic entropy $S(U)$.

##### Step 5: recover the temperature and mean energy

Thermodynamics tells us that

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac{\partial S}{\partial U}
=
\frac1T.
$$
</div>

Let us differentiate the entropy carefully.
With $x=U/\varepsilon$, we have $\partial x/\partial U=1/\varepsilon$, so

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{\partial S}{\partial U}
&=
\frac{k_B}{\varepsilon}
\frac{d}{dx}
\left[
(1+x)\ln(1+x)-x\ln x
\right]
\\
&=
\frac{k_B}{\varepsilon}
\left[
\ln(1+x)+1-\ln x-1
\right]
\\
&=
\frac{k_B}{\varepsilon}
\ln\left(\frac{1+x}{x}\right).
\end{align*}
$$
</div>

Substituting $x=U/\varepsilon$ simplifies the logarithm:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{1+x}{x}
&=
\frac{1+U/\varepsilon}{U/\varepsilon}
\\
&=
\frac{U+\varepsilon}{U}
\\
&=
1+\frac{\varepsilon}{U}.
\end{align*}
$$
</div>

Therefore

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac1T
=
\frac{k_B}{\varepsilon}
\ln\left(1+\frac{\varepsilon}{U}\right).
$$
</div>

Now solve this equation for $U$ one step at a time:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{\varepsilon}{k_BT}
&=
\ln\left(1+\frac{\varepsilon}{U}\right)
\\
\exp\left(\frac{\varepsilon}{k_BT}\right)
&=
1+\frac{\varepsilon}{U}
\\
\frac{\varepsilon}{U}
&=
\exp\left(\frac{\varepsilon}{k_BT}\right)-1
\\
U
&=
\frac{\varepsilon}
{\exp\left(\varepsilon/k_BT\right)-1}.
\end{align*}
$$
</div>

How should we interpret this expression?
Rewrite it as

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
U
&=
\varepsilon\,\bar n,
\\
\bar n
&=
\frac{1}
{\exp\left(\varepsilon/k_BT\right)-1}.
\end{align*}
$$
</div>

The first factor, $\varepsilon$, is the energy carried by one energy element.
The second factor, $\bar n$, is the average number of energy elements held by one resonator.
So the formula simply says

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\text{mean energy}
=
\text{energy per packet}
\times
\text{mean number of packets}.
$$
</div>

It is important that $U$ is an **average energy**, not one of the allowed microscopic energies.
An individual resonator holds an integer number of packets,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
0,\varepsilon,2\varepsilon,3\varepsilon,\ldots,
$$
</div>

but different resonators hold different numbers of packets.
The quantity $U$ is what we obtain after averaging over all these resonators, or equivalently over repeated observations of one resonator in thermal equilibrium.

The ratio $\varepsilon/(k_BT)$ compares the price of one packet with the energy scale supplied by the heat bath:

- If $\varepsilon\ll k_BT$, one packet is cheap. Many packet numbers are thermally accessible, $\bar n$ is large, and the mean energy approaches the classical value $U\approx k_BT$.
- If $\varepsilon\gg k_BT$, even the first packet is expensive. The resonator spends most of its time at zero packets, $\bar n$ is exponentially small, and $U\approx\varepsilon e^{-\varepsilon/k_BT}$.

This is the mechanism that will eventually remove the ultraviolet catastrophe.
Once $\varepsilon=h\nu$, high-frequency resonators have more expensive packets and therefore contain less thermal energy on average.

##### Step 6: why the energy element cannot disappear

So far $\varepsilon$ could still be dismissed as a temporary counting device.
Boltzmann had also divided continuous phase space into finite cells when counting states, but in a classical calculation the cells can be made arbitrarily small at the end.
Let us try the same thing here.

For small $\varepsilon$, expand the exponential:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
e^{\varepsilon/k_BT}
\approx
1+\frac{\varepsilon}{k_BT}.
$$
</div>

The mean energy then becomes

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
U
&\approx
\frac{\varepsilon}
{1+\varepsilon/k_BT-1}
\\
&=
\frac{\varepsilon}{\varepsilon/k_BT}
\\
&=
k_BT.
\end{align*}
$$
</div>

In other words,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\lim_{\varepsilon\rightarrow0}U
=
k_BT,
$$
</div>

which drops us straight back into equipartition and the ultraviolet catastrophe.
The finite energy element is not an innocent regulator that can be removed after the counting.
The whole spectrum depends on keeping it finite.

##### Step 7: why the element must be $h\nu$

The energy element could in principle still depend on the resonator frequency in some unknown way, $\varepsilon=\varepsilon(\nu)$.
But the measured blackbody spectrum obeys Wien's displacement law: its shape depends on frequency and temperature through the ratio $\nu/T$.

Our mean energy contains the dimensionless ratio

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\frac{\varepsilon(\nu)}{k_BT}.
$$
</div>

For this ratio to depend on $\nu/T$, the numerator must be proportional to $\nu$.
Planck therefore had to write

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
\varepsilon=h\nu.
}
$$
</div>

where $h$ is the new universal proportionality constant.
The total energy $E=P\varepsilon$ is therefore assembled from integer multiples of $h\nu$.
Likewise, an individual resonator can hold $p_i$ elements and therefore has energy

<div style="overflow-x: auto; overflow-y: hidden;">
$$
E_i=p_i h\nu.
$$
</div>

In modern notation we rename the integer $p_i$ to $n$ and write the allowed oscillator energies as

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\boxed{
E_n=nh\nu,
\qquad
n=0,1,2,\ldots
}
$$
</div>

Planck presented this statistical argument on 14 December 1900.
The historical caveat matters here: he had introduced finite energy elements for the resonators exchanging energy with the field.
He had not yet made Einstein's later claim that freely propagating light itself consists of localized quanta.
The light quantum and the photon interpretation were still ahead.

#### The modern partition-function route

With the quantized energy levels in hand, the modern calculation is much shorter because the combinatorics is packaged into a partition function.
Let

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\beta=\frac{1}{k_BT}.
$$
</div>

For one mode with energies $E_n=nh\nu$, the partition function is a geometric series:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
Z_\nu
&=
\sum_{n=0}^{\infty}e^{-\beta E_n}
\\
&=
\sum_{n=0}^{\infty}e^{-\beta nh\nu}
\\
&=
\frac{1}{1-e^{-\beta h\nu}}.
\end{align*}
$$
</div>

The logarithmic derivative of $Z_\nu$ gives the mean energy:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\mathbb{E}[E_\nu]
&=
-\frac{\partial}{\partial\beta}\ln Z_\nu
\\
&=
-\frac{\partial}{\partial\beta}
\left[-\ln\left(1-e^{-\beta h\nu}\right)\right]
\\
&=
\boxed{
\frac{h\nu}{e^{\beta h\nu}-1}
}
=
\boxed{
\frac{h\nu}{e^{h\nu/k_BT}-1}
}.
\end{align*}
$$
</div>

The dimensionless ratio controlling this expression is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
x
=
\frac{h\nu}{k_BT}.
$$
</div>

It compares the energy price $h\nu$ of one excitation with the thermal budget $k_BT$.
This is the comparison that classical physics was missing.

For $x\ll1$, one energy step is cheap.
Many levels are populated, and $e^x-1\approx x$ gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\mathbb{E}[E_\nu]
\approx
\frac{h\nu}{h\nu/k_BT}
=
k_BT.
$$
</div>

So the classical result is not thrown away.
It reappears whenever the energy spacing is small compared with the thermal energy.

For $x\gg1$, even the first step costs much more than the heat bath typically has available:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\mathbb{E}[E_\nu]
\approx
h\nu e^{-h\nu/k_BT}.
$$
</div>

The high-frequency modes have not vanished from the cavity.
They are still present in the geometric mode count.
They are simply exponentially unlikely to be excited.

{% include_relative html/2026-11-01-QuantumPhysics.html widget="planck-quantization" %}

All that remains is to multiply the unchanged mode density by the new mean energy:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
u(\nu,T)
&=
g(\nu)\,\mathbb{E}[E_\nu]
\\
&=
\frac{8\pi\nu^2}{c^3}
\frac{h\nu}{e^{h\nu/k_BT}-1}
\\
&=
\boxed{
\frac{8\pi h\nu^3}{c^3}
\frac{1}{e^{h\nu/k_BT}-1}
}.
\end{align*}
$$
</div>

This is Planck's radiation law.
At low frequencies, it reduces to Rayleigh-Jeans because the energy levels are effectively dense on the thermal scale.
At high frequencies, the exponential suppression wins against the $\nu^2$ growth in the number of modes.
The spectrum turns over, and the total energy remains finite.

The decisive change is easy to write but hard to overstate.
Classical physics allowed each mode to draw energy from a continuum.
Planck's counting replaced that continuum by an integer $n$ multiplied by a frequency-dependent step $h\nu$.
Once high-frequency modes became correspondingly expensive, the infinite classical energy bill finally stopped adding up.
