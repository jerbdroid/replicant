use replicant_script_sdk::prelude::*;

#[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptComponent)]
pub struct Velocity {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, ScriptProperties)]
pub struct GuestMover {
    #[prop(min = 0.0, max = 100.0, display = "Move Speed")]
    pub speed: f32,
    pub ticks: u32,
}

impl ScriptBehavior for GuestMover {
    fn on_spawn(&mut self, ctx: &mut ScriptContext<'_>) {
        ctx.log_info(format!("guest spawned {}", ctx.name().unwrap_or("unnamed")));
        ctx.emit_event("guest::spawned", &self.speed);
    }

    fn on_fixed_update(&mut self, ctx: &mut ScriptContext<'_>, _dt: f32) {
        self.ticks += 1;
        let axis = ctx.input_axis_2d("move");
        if let Some(vel) = ctx.get_mut::<Velocity>() {
            vel.x = axis.x * self.speed;
            vel.y = axis.y * self.speed;
        }
    }
}

fn integrate_velocity(world: &mut ScriptWorld) {
    let dt = world.time().fixed_delta_seconds;
    world.for_each_transform_mut_and::<Velocity>(|_entity, tf, vel| {
        tf.translation.x += vel.x * dt;
        tf.translation.y += vel.y * dt;
    });
}

fn register(app: &mut ScriptApp) {
    app.register_component::<Velocity>("guest::Velocity")
        .register_behavior::<GuestMover>("guest::GuestMover")
        .add_fixed_system_in(ScriptStage::PostBehavior, integrate_velocity);
}

replicant_script_sdk::export_script_module!(register);
