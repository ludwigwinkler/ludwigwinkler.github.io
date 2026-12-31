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

### Part 2: Planck makes the energy countable

The modern derivation starts with the energy levels

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
E_n
&=
nh\nu,
\qquad
n=0,1,2,\ldots
\end{align*}
$$
</div>

and then plugs them into a partition function.
This route is short and we will take it below.
But Planck travelled in the other direction.
He had found a radiation law that matched the measurements and now needed an entropy that could produce it.

#### Planck reluctantly starts counting

Planck modelled the matter in the cavity walls as tiny charged oscillators, which he called resonators.
A resonator at frequency $\nu$ exchanges energy with radiation at the same frequency.

Planck had resisted Boltzmann's probabilistic interpretation of entropy for years.
In December 1900 he used it anyway.
Boltzmann's relation was the bridge he needed between a macroscopic entropy $S$ and a microscopic count $W$,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
S
&=
k_B\ln W.
\end{align*}
$$
</div>

So what is $W$?
It is the number of microscopic arrangements which all look the same from the outside.
We can measure the total energy of the wall, but not which resonator holds which part of it, and $W$ counts the ways of handing that energy out.
(The letter comes from the German _Wahrscheinlichkeit_, probability, although it is a count and usually an enormous one.)

And why the logarithm?
Take two separate walls which can be arranged in $W_1$ and $W_2$ ways.
Every arrangement of the first can be paired with every arrangement of the second, so the counts multiply, whereas thermodynamics tells us that their entropies add up.
The logarithm is exactly the function which turns the one into the other,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
S_{12}
&=
k_B\ln(W_1W_2)
\\
&=
k_B\ln W_1+k_B\ln W_2
\\
&=
S_1+S_2.
\end{align*}
$$
</div>

The constant $k_B$ merely converts the pure number $\ln W$ into the units of thermodynamic entropy.

What exactly are we counting?

Let us take $N$ distinguishable resonators with the same frequency and total energy $E$.
They are distinguishable because resonator 1 sits at a different location in the wall than resonator 2.
Swapping their energies therefore gives us a different microscopic assignment.

If the energy is continuous, the first resonator may hold $0.1E$, or $0.1001E$, or $0.10001E$, and so on.
There are uncountably many such assignments.
That makes $W$ a rather unfortunate thing to count.

Planck's move was to introduce a small energy element $\varepsilon$ such that every resonator can only hold a whole number of them.
The total energy is the sum over all resonators, which we can take apart one equality at a time,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
E
&=
\sum_{i=1}^{N}E_i
&&\leftarrow \text{$E_i$ is the energy of resonator $i$}
\\
&=
\sum_{i=1}^{N}p_i\varepsilon
&&\leftarrow \text{resonator $i$ holds $p_i$ packets}
\\
&=
P\varepsilon
&&\leftarrow \text{$P$ is the total number of packets}
\end{align*}
$$
</div>

where $p_i\in\\{0,1,2,\ldots\\}$ and $P=\sum_{i=1}^{N}p_i$.

Instead of arbitrary real-valued energies, our microscopic states are now integer tuples $(p_1,\ldots,p_N)$ whose entries add up to $P$.
Planck introduced the counting trick of dealing with packets of energy to just get the entropy working.
Two discrete things should not be mixed up here: we do have discrete number of nodes/oscillators as they are defined by the total length of the box, but the energy was continuous so far and we now expressed it as a sum over all oscillators with each oscillator having a number $p_i$ of energy packets.

The consequence is that we now have a finite and discrete number of energy packets $\varepsilon$ that we can distribute over our finite resonators $i$.
Fortunately for us, how many combinations there are to distribute some number $k$ over locations $n$ can be nicely computed by the binomial coefficient.
The binomial coefficient $\binom{n}{k}=\frac{n!}{k!(n-k)!}$ counts in how many ways we can pick $k$ out of $n$ positions.
So all we have to do is write every tuple as a row of positions.

Every log has $P$ packets and $N-1$ moves, so it is $P+N-1$ entries long.
And as soon as we know which $P$ of these entries are packets, we know the whole tuple.
Counting tuples is therefore the same as picking $P$ out of $P+N-1$ positions,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
W
&=
\binom{P+N-1}{P}
\\
&=
\frac{(P+N-1)!}{P!(N-1)!}.
\end{align*}
$$
</div>

For our tiny wall this gives $\binom{4}{2}=6$ different ways to hand out two packets.

<details markdown="1" style="margin: 1.25em 0; padding: 0.75em 1em; border: 1px solid #dce5e9; border-radius: 6px;">
<summary><strong>Derivation: why $P+N-1$?</strong></summary>

Let's picture the $N=3$ resonators as three boxes side by side and drop $P=2$ packets into them, for instance one into the first and one into the third,

```
+-------+-------+-------+
|   o   |       |   o   |
+-------+-------+-------+
```

The bottom, the top and the two outer sides are the same for every assignment, so they tell us nothing and we can erase them.
All that is left are the packets and the inner walls,

```
o | | o
```

There are $P$ packets and, since $N$ boxes side by side have $N-1$ walls between them, $N-1$ walls.
Together that is a line of $P+N-1$ symbols.

Every assignment is one particular ordering of these symbols,

```
o o | |     (2,0,0)
o | o |     (1,1,0)
o | | o     (1,0,1)
| o o |     (0,2,0)
| o | o     (0,1,1)
| | o o     (0,0,2)
```

So we start with $P+N-1$ empty places, choose $P$ of them for the packets and the walls fill up the rest, which is exactly $\binom{P+N-1}{P}$.

Why not simply $\binom{N}{P}$?
That would choose $P$ out of the $N$ resonators and give each of them one packet.
For our tiny wall we get $\binom{3}{2}=3$, which misses $(2,0,0)$, $(0,2,0)$ and $(0,0,2)$.
A resonator can hold more than one packet, so we can't choose among resonators.
The places in the line on the other hand are each used exactly once.

</details>

The widget below lets you play with exactly these assignments.
Every red dot is one packet $\varepsilon$, every oscillator is one slot, and moving the dots changes $(p_1,\ldots,p_N)$ while keeping $P$ fixed.

Boltzmann now tells us to take the logarithm of this count,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{S_N}{k_B}
&=
\ln W
\\
&=
\ln(P+N-1)!-\ln P!-\ln(N-1)!.
\end{align*}
$$
</div>

Here $S_N$ is the entropy of all $N$ resonators together.
Both $P$ and $N$ are macroscopic numbers, so we use $\ln n!\approx n\ln n-n$ and neglect the difference between $N-1$ and $N$.
This gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align}
\frac{S_N}{k_B}
&=
\color{blue}{\ln(P+N-1)!}
-\color{red}{\ln P!}
-\color{green}{\ln(N-1)!}
\notag
\\
&\approx
\color{blue}{\left[(P+N)\ln(P+N)\cancel{-(P+N)}\right]}
-\color{red}{\left[P\ln P\cancel{-P}\right]}
-\color{green}{\left[N\ln N \cancel{-N}\right]}
\notag
\\
&=
\color{blue}{(P+N)\ln(P+N)}
-\color{red}{P\ln P}
-\color{green}{N\ln N}.
\end{align}
$$
</div>

The non-logarithmic terms from Stirling's approximation have cancelled.
Now let $U=E/N$ be the mean energy of one resonator out of N and abbreviate the mean number of packets per resonator $\mathbb{E}[p]$ by

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\mathbb{E}[p]
=
\frac{P}{N}
=
\frac{E}{N\varepsilon}
=
\frac{U}{\varepsilon}.
\end{align*}
$$
</div>

Technically, we should use something like $\bar{p}$ but I like consistent and indicative notation which slightly abuse notation for the sake of reducing the notational complexity.
The equation above says little else than saying that we divide the per resonator energy $U$ by the elementary unit of energy $\varepsilon$ which gives us the packets of energy per resonator.
Then we have the total packets $P=N\mathbb{E}[p]$ and $P+N=N(\mathbb{E}[p]+1)$.
Plugging both into the entropy, one replacement at a time, we first get

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{S_N}{k_B}
&\approx
(P+N)\ln(P+N)
-P\ln P
-N\ln N
\\
&=
N(\mathbb{E}[p]+1)\ln\left[N(\mathbb{E}[p]+1)\right]
-N\mathbb{E}[p]\ln(N\mathbb{E}[p])
-N\ln N.
\end{align*}
$$
</div>

The logarithm of a product is the sum of the logarithms, such that we can pull $\ln N$ out of the first two terms,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{S_N}{k_B}
&\approx
N(\mathbb{E}[p]+1)\left[\ln N+\ln(\mathbb{E}[p]+1)\right]
-N\mathbb{E}[p]\left[\ln N+\ln\mathbb{E}[p]\right]
-N\ln N.
\end{align*}
$$
</div>

Multiplying out the brackets shows that every $\ln N$ has a partner with the opposite sign,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{S_N}{k_B}
&\approx
\cancel{\color{blue}{N\mathbb{E}[p]\ln N}}
+\cancel{\color{red}{N\ln N}}
+N(\mathbb{E}[p]+1)\ln(\mathbb{E}[p]+1)
\\
&\quad
-\cancel{\color{blue}{N\mathbb{E}[p]\ln N}}
-N\mathbb{E}[p]\ln\mathbb{E}[p]
-\cancel{\color{red}{N\ln N}}
\\
&=
N(\mathbb{E}[p]+1)\ln(\mathbb{E}[p]+1)
-N\mathbb{E}[p]\ln\mathbb{E}[p]
\\
&=
N\left[(1+\mathbb{E}[p])\ln(1+\mathbb{E}[p])-\mathbb{E}[p]\ln \mathbb{E}[p]\right].
\end{align*}
$$
</div>

What is left is $N$ times a term which only depends on the mean number of packets.
Dividing by $N$ and substituting $\mathbb{E}[p]=U/\varepsilon$ leaves the entropy of one resonator,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
S(U)
&=
k_B
\left[
\left(1+\frac{U}{\varepsilon}\right)
\ln\left(1+\frac{U}{\varepsilon}\right)
-
\frac{U}{\varepsilon}
\ln\left(\frac{U}{\varepsilon}\right)
\right].
\end{align*}
$$
</div>

We started with a row of dots and dividers.
After taking the logarithm and sending $P$ and $N$ to macroscopic sizes, the same count has turned into a smooth thermodynamic entropy.

Thermodynamics relates this entropy to the temperature through

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{\partial S}{\partial U}
&=
\frac{1}{T}.
\end{align*}
$$
</div>

Differentiating with the product rule, where each inner derivative brings out a $1/\varepsilon$, gives

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{\partial S}{\partial U}
&=
k_B
\left\{
\color{blue}{\frac{\partial}{\partial U}\left[\left(1+\frac{U}{\varepsilon}\right)\ln\left(1+\frac{U}{\varepsilon}\right)\right]}
-\color{red}{\frac{\partial}{\partial U}\left[\frac{U}{\varepsilon}\ln\left(\frac{U}{\varepsilon}\right)\right]}
\right\}
\\
&=
k_B
\left\{
\color{blue}{\left[
\ln\left(1+\frac{U}{\varepsilon}\right)\frac{\partial}{\partial U}\left(1+\frac{U}{\varepsilon}\right)
+\left(1+\frac{U}{\varepsilon}\right)\frac{\partial}{\partial U}\ln\left(1+\frac{U}{\varepsilon}\right)
\right]}
-\color{red}{\left[
\ln\left(\frac{U}{\varepsilon}\right)\frac{\partial}{\partial U}\frac{U}{\varepsilon}
+\frac{U}{\varepsilon}\frac{\partial}{\partial U}\ln\left(\frac{U}{\varepsilon}\right)
\right]}
\right\}
\\
&=
k_B
\left\{
\color{blue}{\left[
\frac{1}{\varepsilon}\ln\left(1+\frac{U}{\varepsilon}\right)
+\left(1+\frac{U}{\varepsilon}\right)\frac{1/\varepsilon}{1+U/\varepsilon}
\right]}
-\color{red}{\left[
\frac{1}{\varepsilon}\ln\left(\frac{U}{\varepsilon}\right)
+\frac{U}{\varepsilon}\frac{1/\varepsilon}{U/\varepsilon}
\right]}
\right\}
\\
&=
\frac{k_B}{\varepsilon}
\left[
\color{blue}{\ln\left(1+\frac{U}{\varepsilon}\right)
+\cancel{1}}
-\color{red}{\ln\left(\frac{U}{\varepsilon}\right)}
-\color{red}{\cancel{1}}
\right]
\\
&=
\frac{k_B}{\varepsilon}
\ln\left(\frac{1+U/\varepsilon}{U/\varepsilon}\right)
\\
&=
\frac{k_B}{\varepsilon}
\ln\left(1+\frac{\varepsilon}{U}\right).
\end{align*}
$$
</div>

Equating this derivative with $1/T$ and solving for $U$ yields

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\frac{1}{T}
&=
\frac{k_B}{\varepsilon}
\ln\left(1+\frac{\varepsilon}{U}\right)
\\
\frac{\varepsilon}{k_BT}
&=
\ln\left(1+\frac{\varepsilon}{U}\right)
\\
\exp\left(\frac{\varepsilon}{k_BT}\right)
&=
1+\frac{\varepsilon}{U}
\\
U
&=
\frac{\varepsilon}
{\exp\left(\varepsilon/k_BT\right)-1}.
\end{align*}
$$
</div>

This $U$ is the average energy of one resonator.
An individual resonator still holds one of the discrete energies $0,\varepsilon,2\varepsilon,\ldots$.
Different resonators hold different packet numbers, and averaging over them produces the smooth value $U$.

What does this equation singify?
It all hinges on the ratio $\varepsilon / k_B T$.
Let's revisit our original, somewhat simple variant of $\mathbb{E}[p] = U / \varepsilon$.
Rearranging that terms yields $U = \varepsilon \mathbb{E}[p]$.
We can make this split explicit by writing

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
U
&=
\varepsilon
\underbrace{\frac{1}{\exp(\varepsilon/k_BT)-1}}_{\text{mean packet count }\mathbb{E}[p]}
\\
&=
\varepsilon\mathbb{E}[p].
\end{align*}
$$
</div>

If $\varepsilon\ll k_BT$, a packet is cheap and many packet numbers are thermally accessible.
If $\varepsilon\gg k_BT$, even the first packet is expensive and the resonator usually remains at zero.
That second case is exactly the mechanism classical physics was missing.
So what happens to a cold wall?
If the thermal energy $k_BT$ is much smaller than a single packet $\varepsilon$, the exponential in the denominator becomes huge and the $-1$ next to it no longer matters,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
k_BT\ll\varepsilon:
\qquad
\mathbb{E}[p]
&=
\frac{1}{\underbrace{\exp(\varepsilon/k_BT)}_{\gg 1}-1}
\\
&\approx
\exp\left(-\frac{\varepsilon}{k_BT}\right) \qquad \text{(drop the -1 for very large $\exp(\varepsilon /k_B T)$)}
\\
&\approx
0.
\end{align*}
$$
</div>

For very low temperatures, the $k_B T$ will simply not suffice to clear the threshold required to even get working with a single energy packet.
It's similar to people having to clear a certain monetary threshold to even qualify for a loan.

#### Is discrete energy here to stay?

So far $\varepsilon$ might still look like temporary scaffolding.
Boltzmann also divided continuous phase space into small cells when counting, and a classical calculation normally lets the cell size go to zero at the end.
Can we do that here as well?

For $\varepsilon\ll k_BT$, the ratio $x=\varepsilon/k_BT$ is tiny.
The Taylor series of the exponential around $x=0$ is

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\exp(x)
&=
\sum_{n=0}^{\infty}\frac{x^n}{n!}
\\
&=
1+x+\frac{x^2}{2}+\frac{x^3}{6}+\ldots
\end{align*}
$$
</div>

Every further power of a tiny number is much tinier than the one before.
For $x=0.01$ the quadratic term is only $0.00005$, so we can drop everything after the linear term,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\exp\left(\frac{\varepsilon}{k_BT}\right)
&=
1+\frac{\varepsilon}{k_BT}
+\underbrace{\frac{1}{2}\left(\frac{\varepsilon}{k_BT}\right)^2+\ldots}_{\approx 0}
\\
&\approx
1+\frac{\varepsilon}{k_BT}.
\end{align*}
$$
</div>

Consequently,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
U
&\approx
\frac{\varepsilon}
{1+\varepsilon/k_BT-1}
\\
&=
k_BT.
\end{align*}
$$
</div>

There is our old equipartition result again which assigns every resonator the same energy and makes the combined energy of resonators go to an implausible infinity.
If we remove the energy element $\varepsilon$, the ultraviolet catastrophe walks straight back in.
Planck therefore had to keep $\varepsilon$ in general and assign some finite value to it.

But how should this finite packet depend on the resonator frequency?
Experimentalists had already measured something about that.
When you heat up a body, its spectrum keeps the same shape but its peak moves to higher frequencies, in proportion to the temperature.
Double the temperature and the peak sits at twice the frequency,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\nu_{\text{peak}}
&\propto
T.
\end{align*}
$$
</div>

So if we add more (thermal) energy, we get higher frequency and maybe there's just a simple linear relationship?
Planck next put that idea into practice and postulated the following:

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\varepsilon(\nu)
&=
h\nu.
\end{align*}
$$
</div>

which states that the energy packet is proportional to the frequency: a resonator which oscillates twice as fast can only trade energy in packets twice as big.
This has an important consequence that in order to activate a higher frequency, we also need higher "whole sale" packets of energies. 
With that result, let's think about the ultra violet catastrophe: It would imply that we couldn't pump continuous energy into higher frequencies to see them but would imply instead that we would need ever higher chunks of whole sale energy to get a higher frequency even "activated".
For higher frequencies, we would need to aggregate every larger chunks of energy for a specific high frequency, a result that becomes ever less likely due to equipartition!
Remember that equipartition distributes energy evenly.
So if we accept the discrete energy, we can also make equipartition work in our favor!
This is precisely what we saw in the higher frequencies in the observed spectrum: the spectra of higher frequencies drops off!
This is a promising step in the right direction!

The proportionality constant $h$ is Planck's new universal constant.
The allowed resonator energies are therefore

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
E_n
&=
nh\nu,
\qquad
n=0,1,2,\ldots
\end{align*}
$$
</div>

which is the equation we wrote at the start, except now we know where it came from.

So how big is $h$?
We only have to measure two things about a hot body: how much power it radiates and at which wavelength it glows the brightest.
Planck's radiation law, which we will arrive at below, predicts both,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\text{power per area}
&\propto
\frac{k_B^4}{h^3c^2}\,T^4,
\\
\lambda_{\text{peak}}
&\propto
\frac{hc}{k_B}\,\frac{1}{T}.
\end{align*}
$$
</div>

Two equations, two unknowns $h$ and $k_B$.

So how likely is it that a resonator actually gets hold of such a packet?

A resonator borrows its energy $E$ from the rest of the wall, which acts as a heat bath with total energy $E_{\text{tot}}$.
The more the resonator takes, the fewer ways $W_{\text{bath}}$ the bath has to arrange what is left.
With $S=k_B\ln W$ from above and a Taylor expansion, since $E$ is tiny compared to $E_{\text{tot}}$, we obtain

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
P(E)
&\propto
W_{\text{bath}}(E_{\text{tot}}-E)
\\
&=
\exp\left(\frac{S(E_{\text{tot}}-E)}{k_B}\right)
\\
&\approx
\exp\left(\frac{S(E_{\text{tot}})}{k_B}
-\frac{E}{k_B}\underbrace{\frac{\partial S}{\partial E_{\text{tot}}}}_{=1/T}\right)
\\
&\propto
\exp\left(-\frac{E}{k_BT}\right).
\end{align*}
$$
</div>

This is the Boltzmann weight we used for the classical modes, but now the only allowed energies are $E=nh\nu$.
Abbreviating $q=e^{-h\nu/k_BT}$, the probability of holding $p=n$ packets is $P(p=n)\propto q^n$.
The geometric series $\sum_{n=0}^{\infty}q^n=1/(1-q)$ takes care of the normalization,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
P(p=n)
&=
(1-q)\,q^n.
\end{align*}
$$
</div>

Every extra packet makes a state less likely by the same factor $q$.
The chance of holding at least one packet is $1-P(p=0)=q$.
For $h\nu=0.1\,k_BT$ that is about $0.9$, for $h\nu=k_BT$ about $0.37$ and for $h\nu=10\,k_BT$ a measly $0.000045$.

Planck presented this argument on 14 December 1900.
He had quantized the energy exchanged by his material resonators with the field.
He had not yet claimed that freely travelling light consists of localized particles.
Einstein's light quantum and the later photon interpretation were still ahead.

#### The modern shortcut

Once the energies $E_n=nh\nu$ are given to us, the same calculation fits into one partition function.
Let

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\beta
&=
\frac{1}{k_BT}.
\end{align*}
$$
</div>

For one mode at frequency $\nu$, the partition function is the geometric series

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

The logarithmic derivative gives the mean energy,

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
\frac{h\nu}{e^{\beta h\nu}-1}
\\
&=
\frac{h\nu}{e^{h\nu/k_BT}-1}.
\end{align*}
$$
</div>

This is the same expression Planck obtained from his counting argument with $\varepsilon=h\nu$.
At thermal equilibrium, a resonator exchanges energy with the radiation mode at the same frequency, so this is also the mean thermal energy of that field mode.

The whole result is controlled by one ratio,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
x
&=
\frac{h\nu}{k_BT}.
\end{align*}
$$
</div>

For $x\ll1$, the spacing $h\nu$ is small compared with the thermal energy.
Using $e^x-1\approx x$ recovers

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\mathbb{E}[E_\nu]
&\approx
\frac{h\nu}{h\nu/k_BT}
\\
&=
k_BT.
\end{align*}
$$
</div>

Thus classical equipartition remains correct at low frequencies.
The energy levels are simply too close together for their discreteness to matter.

For $x\gg1$, the first excitation already costs much more than the thermal budget and

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
\mathbb{E}[E_\nu]
&\approx
h\nu e^{-h\nu/k_BT}.
\end{align*}
$$
</div>

The high-frequency modes have not disappeared from the cavity.
They are still there, but they are exponentially unlikely to receive even one packet.

All that remains is to multiply the unchanged mode density by this new mean energy,

<div style="overflow-x: auto; overflow-y: hidden;">
$$
\begin{align*}
u(\nu,T)
&=
\underbrace{\frac{8\pi\nu^2}{c^3}}_{\text{modes per frequency and volume}}
\underbrace{\frac{h\nu}{e^{h\nu/k_BT}-1}}_{\text{mean energy per mode}}
\\
&=
\frac{8\pi h\nu^3}{c^3}
\frac{1}{e^{h\nu/k_BT}-1}.
\end{align*}
$$
</div>

This is Planck's radiation law.
At low frequencies it reduces to Rayleigh-Jeans.
At high frequencies the exponential suppression beats the $\nu^2$ growth in the number of modes, the spectrum turns over, and the total energy stays finite.

Classical physics allowed every mode to draw energy from a continuum.
Planck made the smallest possible change to that picture: the mode can only receive an integer number of packets, and each packet costs $h\nu$.
The higher the frequency, the higher the entrance fee.
That finally stops the infinite energy bill.
