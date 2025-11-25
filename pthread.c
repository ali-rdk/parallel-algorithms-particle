#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <pthread.h>
#include <time.h>

#define DIM 2

typedef struct {
    double pos[DIM];
    double vel[DIM];
    double force[DIM];
    double mass;
} Particle;

double interaction_radius = 1.0;
double domain_size = 100.0;

typedef struct {
    int tid;
    int nthreads;
    int n;
    Particle* particles;
    pthread_barrier_t* barrier;
    pthread_mutex_t* pt_mutex;
} ThreadData;

double calculate_force(double distance, double r) {
    if (distance > r || distance == 0.0) return 0.0;
    return (r - distance) / (distance * distance);
}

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

void* worker(void* arg) {
    ThreadData* td = (ThreadData*)arg;
    int tid = td->tid;
    int nthreads = td->nthreads;
    int n = td->n;
    Particle* p = td->particles;
    pthread_barrier_t* barrier = td->barrier;
    pthread_mutex_t* pt_mutex = td->pt_mutex;

    int istart = (n * tid) / nthreads;
    int iend   = (n * (tid + 1)) / nthreads;

    for (;;) {
        pthread_barrier_wait(barrier);

        if (tid == 0) {
            for (int i = 0; i < n; i++) {
                p[i].force[0] = 0.0;
                p[i].force[1] = 0.0;
            }
        }

        pthread_barrier_wait(barrier);

        for (int i = istart; i < iend; i++) {
            for (int j = i + 1; j < n; j++) {

                double dx = p[i].pos[0] - p[j].pos[0];
                double dy = p[i].pos[1] - p[j].pos[1];

                if (dx >  domain_size/2) dx -= domain_size;
                if (dx < -domain_size/2) dx += domain_size;
                if (dy >  domain_size/2) dy -= domain_size;
                if (dy < -domain_size/2) dy += domain_size;

                double distance = sqrt(dx*dx + dy*dy);

                if (distance > 0.0 && distance <= interaction_radius) {

                    double f = calculate_force(distance, interaction_radius);
                    double fx = f * dx / distance;
                    double fy = f * dy / distance;

                    int a = i < j ? i : j;
                    int b = i < j ? j : i;

                    pthread_mutex_lock(&pt_mutex[a]);
                    pthread_mutex_lock(&pt_mutex[b]);

                    p[i].force[0] += fx;
                    p[i].force[1] += fy;
                    p[j].force[0] -= fx;
                    p[j].force[1] -= fy;

                    pthread_mutex_unlock(&pt_mutex[b]);
                    pthread_mutex_unlock(&pt_mutex[a]);
                }
            }
        }

        pthread_barrier_wait(barrier);

        pthread_barrier_wait(barrier);
    }

    return NULL;
}

void update_particles(Particle* p, int n, double dt) {
    for (int i = 0; i < n; i++) {
        p[i].vel[0] += p[i].force[0] / p[i].mass * dt;
        p[i].vel[1] += p[i].force[1] / p[i].mass * dt;

        p[i].pos[0] += p[i].vel[0] * dt;
        p[i].pos[1] += p[i].vel[1] * dt;

        if (p[i].pos[0] < 0) p[i].pos[0] += domain_size;
        if (p[i].pos[0] >= domain_size) p[i].pos[0] -= domain_size;
        if (p[i].pos[1] < 0) p[i].pos[1] += domain_size;
        if (p[i].pos[1] >= domain_size) p[i].pos[1] -= domain_size;
    }
}

int main(int argc, char* argv[]) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <num_particles> <num_steps>\n", argv[0]);
        return 1;
    }

    int n = atoi(argv[1]);
    int steps = atoi(argv[2]);
    int nthreads = 8;

    srand(42);

    Particle* particles = malloc(sizeof(Particle) * n);
    initialize_particles(particles, n);

    pthread_t* threads = malloc(sizeof(pthread_t) * nthreads);
    ThreadData* td = malloc(sizeof(ThreadData) * nthreads);

    pthread_barrier_t barrier;
    pthread_barrier_init(&barrier, NULL, nthreads + 1);

    pthread_mutex_t* pt_mutex = malloc(sizeof(pthread_mutex_t) * n);
    for (int i = 0; i < n; i++)
        pthread_mutex_init(&pt_mutex[i], NULL);

    for (int t = 0; t < nthreads; t++) {
        td[t].tid = t;
        td[t].nthreads = nthreads;
        td[t].n = n;
        td[t].particles = particles;
        td[t].barrier = &barrier;
        td[t].pt_mutex = pt_mutex;

        pthread_create(&threads[t], NULL, worker, &td[t]);
    }

    clock_t t0 = clock();

    for (int step = 0; step < steps; step++) {

        pthread_barrier_wait(&barrier);
        pthread_barrier_wait(&barrier);

        update_particles(particles, n, 0.01);

        pthread_barrier_wait(&barrier);
    }

    clock_t t1 = clock();
    printf("Simulation completed. time: %.6f s\n",
           (double)(t1 - t0) / CLOCKS_PER_SEC);

    /* cancel worker threads */
    for (int t = 0; t < nthreads; t++) pthread_cancel(threads[t]);
    for (int t = 0; t < nthreads; t++) pthread_join(threads[t], NULL);

    /* cleanup */
    for (int i = 0; i < n; i++) pthread_mutex_destroy(&pt_mutex[i]);
    free(pt_mutex);

    pthread_barrier_destroy(&barrier);
    free(threads);
    free(td);
    free(particles);

    return 0;
}
