#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <omp.h>

#define DIM 2

typedef struct {
    double pos[DIM];
    double vel[DIM];
    double force[DIM];
    double mass;
} Particle;

double interaction_radius = 1.0;
double domain_size = 100.0;

void initialize_particles(Particle* particles, int n) {
    for (int i = 0; i < n; i++) {
        for (int d = 0; d < DIM; d++) {
            particles[i].pos[d] = ((double)rand() / RAND_MAX) * domain_size;
            particles[i].vel[d] = 0.0;
            particles[i].force[d] = 0.0;
        }
        particles[i].mass = 1.0;
    }
}

double calculate_force(double distance, double r) {
    if (distance > r || distance == 0) return 0.0;
    return (r - distance) / (distance * distance);
}

void compute_forces(Particle* particles, int n) {

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        for (int d = 0; d < DIM; d++) particles[i].force[d] = 0.0;
    }

    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) {

            double dx = particles[i].pos[0] - particles[j].pos[0];
            double dy = particles[i].pos[1] - particles[j].pos[1];

            if (dx >  domain_size / 2.0) dx -= domain_size;
            if (dx < -domain_size / 2.0) dx += domain_size;
            if (dy >  domain_size / 2.0) dy -= domain_size;
            if (dy < -domain_size / 2.0) dy += domain_size;

            double distance = sqrt(dx * dx + dy * dy);

            if (distance > 0.0 && distance <= interaction_radius) {
                double f = calculate_force(distance, interaction_radius);
                double fx = f * dx / distance;
                double fy = f * dy / distance;

                #pragma omp atomic
                particles[i].force[0] += fx;
                #pragma omp atomic
                particles[i].force[1] += fy;

                #pragma omp atomic
                particles[j].force[0] -= fx;
                #pragma omp atomic
                particles[j].force[1] -= fy;
            }
        }
    }
}

void update_particles(Particle* particles, int n, double dt) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {

        for (int d = 0; d < DIM; d++)
            particles[i].vel[d] += particles[i].force[d] / particles[i].mass * dt;

        for (int d = 0; d < DIM; d++) {
            particles[i].pos[d] += particles[i].vel[d] * dt;

            if (particles[i].pos[d] < 0)
                particles[i].pos[d] += domain_size;

            if (particles[i].pos[d] >= domain_size)
                particles[i].pos[d] -= domain_size;
        }
    }
}

void simulate(Particle* particles, int n, int steps, double dt) {
    printf("starting simulation with %d particles for %d steps...\n", n, steps);

    for (int step = 0; step < steps; step++) {
        compute_forces(particles, n);
        update_particles(particles, n, dt);
    }

    printf("simulation completed!\n");
}

int main(int argc, char* argv[]) {
    int num_cores = 8;
    omp_set_num_threads(num_cores);

    if (argc != 3) {
        printf("usage: %s <num_particles> <num_steps>\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    int steps = atoi(argv[2]);

    srand(42);

    Particle* particles = (Particle*)malloc(n * sizeof(Particle));

    printf("initializing %d particles...\n", n);
    initialize_particles(particles, n);

    clock_t start = clock();

    simulate(particles, n, steps, 0.01);

    clock_t end = clock();

    double elapsed = (double)(end - start) / CLOCKS_PER_SEC;
    printf("execution time: %.6f seconds\n", elapsed);

    free(particles);

    return 0;
}
